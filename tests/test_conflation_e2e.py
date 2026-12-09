from pathlib import Path

import geopandas as gpd
import pytest

from conflation.conflation import conflate
from conflation.merge import _merge_suffixes

DATA_DIR = Path(__file__).parent.parent / "data"
REGION_ID = "ES630-88391aa985fffff"


def _conflate(out_dir: Path, attributes: dict[str, str], attribute_groups=None) -> gpd.GeoDataFrame:
    # OSM comes first, as only the gov buildings have attributes to merge in the test region
    datasets = ["osm", "gov", "msft"]
    conflate(
        datasets=datasets,
        region_id=REGION_ID,
        data_dirs_input=[DATA_DIR / "conflation-test-regions" / name for name in datasets],
        data_dirs_matching=[out_dir / "matching-gov", out_dir / "matching-msft"],
        data_dir_results=out_dir / "merged",
        attribute_mapping=[True, True],
        attributes=attributes,
        h3_res=9,
        model_path=DATA_DIR / "train" / "xgboost-model-eubucco-v1.json",
        db_version="1.0",
        attribute_groups=attribute_groups,
    )
    return gpd.read_parquet(out_dir / "merged" / f"{REGION_ID}.parquet")


def test_conflation_e2e(tmp_path):
    attributes = {
        "height": "weighted_mean",
        "age": "dominant",
        "type": "dominant",
        "floors": "dominant",
        "roof_type": "dominant",  # not available in any dataset
    }

    attribute_groups = {"type": [["residential"], ["commercial", "industrial", "agricultural", "public", "others"]]}

    result = _conflate(tmp_path, attributes, attribute_groups)

    for dataset in ["gov", "msft"]:
        for attr, aggregation in attributes.items():
            for suffix in _merge_suffixes(aggregation, grouped=attr in attribute_groups):
                assert f"{dataset}_{attr}_{suffix}" in result.columns

    for attr in ["height", "age", "type", "floors"]:
        assert result[f"gov_{attr}_merged"].notna().any()
    assert result["gov_roof_type_merged"].isna().all()

    # Attributes that are not configured are not merged
    assert "gov_residential_type_merged" not in result.columns

    # Uncertainty: value ranges contain the merged value, overlaps are within [0, 1]
    height = result.dropna(subset=["gov_height_merged"])
    assert (height["gov_height_confidence_lower"] <= height["gov_height_merged"] + 1e-9).all()
    assert (height["gov_height_merged"] <= height["gov_height_confidence_upper"] + 1e-9).all()
    for attr in ["age", "type", "floors"]:
        confidence = result[f"gov_{attr}_confidence"].dropna()
        assert not confidence.empty
        assert confidence.between(0, 1).all()

    # The share of the merged type's group is at least the share of the merged type itself
    types = result.dropna(subset=["gov_type_confidence"])
    assert (types["gov_type_confidence_group"] >= types["gov_type_confidence"] - 1e-9).all()
    assert types["gov_type_confidence_group"].between(0, 1).all()
    assert "gov_age_confidence_group" not in result.columns

    years = result["gov_age_merged"].dropna()
    assert (years % 1 == 0).all()


def test_unknown_aggregation_raises(tmp_path):
    with pytest.raises(ValueError, match="Unknown aggregations: .*'median'"):
        _conflate(tmp_path, {"height": "median"})


@pytest.mark.parametrize("attribute_groups, message", [
    ({"height": [["a"]]}, "only supported for merged categorical attributes"),
    ({"status": [["a"]]}, "only supported for merged categorical attributes"),
    ({"type": [["a", "b"], ["b"]]}, "not disjoint"),
])
def test_invalid_attribute_groups_raise(tmp_path, attribute_groups, message):
    with pytest.raises(ValueError, match=message):
        _conflate(tmp_path, {"height": "weighted_mean", "type": "dominant"}, attribute_groups)
