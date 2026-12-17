from pathlib import Path

import geopandas as gpd
import pytest

from conflation.conflation import conflate

DATA_DIR = Path(__file__).parent.parent / "data"
REGION_ID = "ES630-88391aa985fffff"


def _conflate(out_dir: Path, attributes: dict[str, str], **kwargs) -> gpd.GeoDataFrame:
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
        **kwargs,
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

    result = _conflate(tmp_path, attributes)

    for dataset in ["gov", "msft"]:
        for attr in attributes:
            for suffix in ["merged", "source_ids", "confidence", "unit_ioa", "unit_iou"]:
                assert f"{dataset}_{attr}_{suffix}" in result.columns

    for attr in ["height", "age", "type", "floors"]:
        assert result[f"gov_{attr}_merged"].notna().any()
    assert result["gov_roof_type_merged"].isna().all()

    # Attributes that are not configured are not merged
    assert "gov_residential_type_merged" not in result.columns

    years = result["gov_age_merged"].dropna()
    assert (years % 1 == 0).all()


def test_unknown_aggregation_raises(tmp_path):
    with pytest.raises(ValueError, match="Unknown aggregations: .*'median'"):
        _conflate(tmp_path, {"height": "median"})


def test_n_jobs_does_not_change_the_result(tmp_path):
    attributes = {"height": "weighted_mean", "type": "dominant"}
    one = _conflate(tmp_path / "one", attributes, n_jobs=1)
    three = _conflate(tmp_path / "three", attributes, n_jobs=3)

    cols = [c for c in one.columns if c.endswith(("_merged", "_source_ids"))] + ["id_source", "dataset"]
    assert cols
    assert one[cols].astype(str).equals(three[cols].astype(str))


@pytest.mark.parametrize("n_jobs", [0, -1, 2.0])
def test_invalid_n_jobs_raises(tmp_path, n_jobs):
    with pytest.raises(ValueError, match="n_jobs must be a positive integer"):
        _conflate(tmp_path, {"height": "weighted_mean"}, n_jobs=n_jobs)
