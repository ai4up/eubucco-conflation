import pandas as pd
import pytest

from conflation.conflation import _check_column_types


def _check(tmp_path, **columns):
    """Checks one dataset per keyword argument, each with the given values in the column 'floor_area'."""
    for name, values in columns.items():
        (tmp_path / name).mkdir()
        pd.DataFrame({"floor_area": values}).to_parquet(tmp_path / name / "region.parquet")

    datasets = [*columns, "missing"]  # datasets without data for the region are ignored
    _check_column_types("region", datasets, [tmp_path / name for name in datasets])


def test_conflicting_types_raise(tmp_path):
    with pytest.raises(ValueError, match="floor_area: {'gov': 'number', 'osm': 'string', 'msft': 'number'}"):
        _check(tmp_path, gov=[1300, 250], osm=["1300", None], msft=[1.5, 2.0])


@pytest.mark.parametrize("values", [
    [1.5, None],  # integers and floats can be combined
    [None, None],  # empty columns without type
    [float("nan")] * 2,
    pd.array([None, None], dtype="string"),  # empty text column
])
def test_compatible_types_pass(tmp_path, values):
    _check(tmp_path, gov=[1300, 250], osm=values)


def test_categorical_and_text_are_compatible(tmp_path):
    _check(tmp_path, gov=pd.Categorical(["a", "b"]), osm=["a", "b"])
