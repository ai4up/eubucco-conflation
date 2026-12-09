import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from conflation.merge import AGGREGATIONS, _merge_attributes_by_intersection


@pytest.mark.parametrize("aggregation, values, areas, expected", [
    ("weighted_mean", [10.0, 5.0], [60, 40], 8.0),
    # Largest total area wins, not the largest single intersection
    ("dominant", ["a", "b", "b"], [50, 30, 30], "b"),
    # Numerical values are selected, not averaged
    ("dominant", [1955.0, 1990.0], [60, 40], 1955.0),
])
def test_aggregations(aggregation, values, areas, expected):
    # A second building with reversed areas checks that buildings are aggregated independently
    mapping = pd.DataFrame({
        "building_id_1": ["e1"] * len(values) + ["e2"],
        "value": values + [values[0]],
        "area_int": areas + [1],
    })

    result = AGGREGATIONS[aggregation](mapping, "value")

    assert result["e1"] == expected
    assert result["e2"] == values[0]


def _merge_single_building(new: gpd.GeoDataFrame, attributes: dict[str, str], attribute_groups=None) -> pd.Series:
    existing = gpd.GeoDataFrame(
        {"block_id": ["block_e"]}, index=["e1"], geometry=[box(0, 0, 10, 10)], crs="EPSG:3035",
    )
    new = new.assign(block_id="block_n")
    matching_blocks = pd.DataFrame({"block_id_existing": ["block_e"], "block_id_new": ["block_n"]})
    return _merge_attributes_by_intersection(existing, new, matching_blocks, attributes, attribute_groups).loc["e1"]


def test_merge_attributes_by_intersection():
    # One existing building (10m x 10m), covered to 60% by new building n1 and to 40% by n2
    existing = gpd.GeoDataFrame(
        {"block_id": ["block_e"], "height": [7.0]},
        index=["e1"], geometry=[box(0, 0, 10, 10)], crs="EPSG:3035",
    )
    new = gpd.GeoDataFrame(
        {"block_id": ["block_n", "block_n"], "height": [10.0, 5.0], "roof_type": [None, "flat"]},
        index=["n1", "n2"], geometry=[box(0, 0, 6, 10), box(6, 0, 10, 10)], crs="EPSG:3035",
    )
    matching_blocks = pd.DataFrame({"block_id_existing": ["block_e"], "block_id_new": ["block_n"]})
    attributes = {"height": "weighted_mean", "roof_type": "dominant", "status": "dominant"}

    merged = _merge_attributes_by_intersection(existing, new, matching_blocks, attributes).loc["e1"]

    assert merged["height"] == 7.0  # original value is not overwritten
    assert merged["height_merged"] == pytest.approx(8.0)
    assert sorted(merged["height_source_ids"]) == ["n1", "n2"]
    assert sorted(merged["height_source_values"]) == [5.0, 10.0]
    # Numerical attributes: range of source values
    assert merged["height_confidence_lower"] == 5.0
    assert merged["height_confidence_upper"] == 10.0
    assert "height_confidence" not in merged.index

    # Buildings without a value are ignored
    assert merged["roof_type_merged"] == "flat"
    assert merged["roof_type_source_ids"] == ["n2"]
    assert merged["roof_type_source_values"] == ["flat"]
    # Categorical attributes: intersection over area of the sources with the dominant value
    assert merged["roof_type_confidence"] == pytest.approx(0.4)
    assert "roof_type_confidence_lower" not in merged.index

    # Attributes missing from the new dataset result in empty columns
    for suffix in ["merged", "source_ids", "source_values", "confidence"]:
        assert pd.isna(merged[f"status_{suffix}"])


def test_categorical_confidence_only_counts_dominant_value():
    # Existing building (10m x 10m) covered by three tiles: 50% and 20% "residential", 30% "commercial"
    new = gpd.GeoDataFrame(
        {"type": ["residential", "commercial", "residential"]},
        index=["n1", "n2", "n3"],
        geometry=[box(0, 0, 5, 10), box(5, 0, 8, 10), box(8, 0, 10, 10)],
        crs="EPSG:3035",
    )

    merged = _merge_single_building(new, {"type": "dominant"})

    assert merged["type_merged"] == "residential"
    assert sorted(merged["type_source_ids"]) == ["n1", "n2", "n3"]
    assert merged["type_confidence"] == pytest.approx(0.7)


def test_categorical_confidence_partial_overlap():
    # A single source covering 60% of the existing building and nothing else
    new = gpd.GeoDataFrame(
        {"type": ["residential"]}, index=["n1"], geometry=[box(0, 0, 6, 10)], crs="EPSG:3035",
    )

    merged = _merge_single_building(new, {"type": "dominant"})

    assert merged["type_confidence"] == pytest.approx(0.6)


GROUPS = {"type": [["residential"], ["commercial", "industrial"]]}


def _tiles(types: list[str], widths: list[float]) -> gpd.GeoDataFrame:
    """Source buildings side by side, together covering 90% of a 10m x 10m existing building."""
    lefts = [sum(widths[:i]) for i in range(len(widths))]
    return gpd.GeoDataFrame(
        {"type": types},
        index=[f"n{i + 1}" for i in range(len(types))],
        geometry=[box(left, 0, left + width, 9) for left, width in zip(lefts, widths)],
        crs="EPSG:3035",
    )


def test_group_confidence_follows_merged_value():
    # The merged type decides the group, even if the other group covers more area (54% vs. 36%)
    new = _tiles(["residential", "commercial", "industrial"], [4, 3.5, 2.5])

    merged = _merge_single_building(new, {"type": "dominant"}, GROUPS)

    assert merged["type_merged"] == "residential"
    assert merged["type_confidence"] == pytest.approx(0.36)
    assert merged["type_confidence_group"] == pytest.approx(0.36)
    assert merged["type_source_values"] == ["residential", "commercial", "industrial"]


def test_group_confidence_sums_values_of_group():
    new = _tiles(["commercial", "residential", "industrial"], [4, 3.5, 2.5])

    merged = _merge_single_building(new, {"type": "dominant"}, GROUPS)

    assert merged["type_merged"] == "commercial"
    assert merged["type_confidence"] == pytest.approx(0.36)
    assert merged["type_confidence_group"] == pytest.approx(0.585)


def test_values_without_group_form_their_own_group():
    new = _tiles(["public", "commercial", "industrial"], [5, 2.5, 2.5])

    merged = _merge_single_building(new, {"type": "dominant"}, GROUPS)

    assert merged["type_merged"] == "public"
    assert merged["type_confidence_group"] == pytest.approx(0.45)


def test_group_confidence_only_for_grouped_attributes():
    new = _tiles(["residential"], [10]).assign(roof_type="flat")

    merged = _merge_single_building(new, {"type": "dominant", "roof_type": "dominant"}, GROUPS)

    assert merged["type_confidence_group"] == pytest.approx(0.9)
    assert "roof_type_confidence_group" not in merged.index
