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
    group = pd.DataFrame({"value": values, "area_int": areas})

    assert AGGREGATIONS[aggregation](group, "value") == expected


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
    assert merged["height_confidence"] == pytest.approx(1.0)

    # Buildings without a value are ignored
    assert merged["roof_type_merged"] == "flat"
    assert merged["roof_type_source_ids"] == ["n2"]
    assert merged["roof_type_confidence"] == pytest.approx(0.4)

    # Attributes missing from the new dataset result in empty columns
    for suffix in ["merged", "source_ids", "confidence", "unit_ioa", "unit_iou"]:
        assert pd.isna(merged[f"status_{suffix}"])
