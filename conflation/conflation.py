from pathlib import Path
import logging
import itertools

import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from conflation.pairs import determine_candidate_pairs
from conflation.alignment import correct_local_shift
from conflation.feateng import calculate_matching_features
from conflation.prediction import predict_match
from conflation.merge import AGGREGATIONS, MERGE_SUFFIXES, NUMERICAL_AGGREGATIONS, block_wise_merge
from conflation.geoutil import deduplicate, generate_blocks, blocks_id_mapping, groupby_apply


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


def conflate(
    datasets: list[str],
    region_id: str,
    data_dirs_input: list[str],
    data_dirs_matching: list[str],
    data_dir_results: str,
    attribute_mapping: list[bool],
    attributes: dict[str, str],
    h3_res: int,
    model_path: str,
    db_version: str,
    attribute_groups: dict[str, list[list]] | None = None,
) -> None:
    """
    Conflates the building datasets of a region, in order of priority.

    attribute_mapping: For each dataset after the first, whether to merge its attributes into the existing buildings.
    attributes: Attributes to merge, as column name -> aggregation (see AGGREGATIONS in merge.py).
    attribute_groups: Optional groups of values per categorical attribute, as column name -> list of disjoint
        value groups. For each, the share of the building covered by sources in the merged value's group is reported.
    """
    attribute_groups = attribute_groups or {}
    _validate_attributes(attributes, attribute_groups)

    model_path = Path(model_path)
    data_dir_results = Path(data_dir_results)
    data_dir_results.mkdir(parents=True, exist_ok=True)
    results_path = data_dir_results / f"{region_id}.parquet"

    if results_path.exists():
        logger.info(f"Conflated data already exists for {region_id}, skipping.")
        return

    _check_column_types(region_id, datasets, data_dirs_input)

    ref_index, reference_data = _get_first_existing_parquet(region_id, data_dirs_input)
    reference_data["dataset"] = datasets[ref_index]
    reference_data = deduplicate(reference_data, tolerance=0.25)

    for data_dir, matching_dir, mapping, name in zip(data_dirs_input[ref_index+1:], data_dirs_matching[ref_index:], attribute_mapping[ref_index:], datasets[ref_index+1:]):
        new_data_path = Path(data_dir, f"{region_id}.parquet")
        matching_path = Path(matching_dir, f"{region_id}.parquet")
        matching_path.parent.mkdir(parents=True, exist_ok=True)

        if not new_data_path.exists():
            logger.warning(f"No data found for {region_id} in {data_dir}, skipping.")
            continue

        new_data = gpd.read_parquet(new_data_path).set_index("id")
        new_data["dataset"] = name
        new_data = deduplicate(new_data, tolerance=0.25)
        reference_data = conflate_pair(reference_data, new_data, h3_res, model_path, matching_path, mapping, attributes, attribute_groups)

        if mapping:
            reference_data = reference_data.rename(columns={f"{attr}_{suffix}": f"{name}_{attr}_{suffix}" for attr, suffix in itertools.product(attributes, MERGE_SUFFIXES)})
            reference_data = reference_data.rename(columns={"matching_confidence": f"{name}_matching_confidence"})

    reference_data = _generate_unique_id(reference_data, db_version)

    if "block_id" not in reference_data.columns:
        reference_data = _generate_block_id(reference_data)

    reference_data.to_parquet(results_path)


def _validate_attributes(attributes: dict[str, str], attribute_groups: dict[str, list[list]]) -> None:
    unknown = set(attributes.values()) - set(AGGREGATIONS)
    if unknown:
        raise ValueError(f"Unknown aggregations: {sorted(unknown)}. Available: {list(AGGREGATIONS)}.")

    for attr, groups in attribute_groups.items():
        if attributes.get(attr) not in AGGREGATIONS or attributes[attr] in NUMERICAL_AGGREGATIONS:
            raise ValueError(f"Groups are only supported for merged categorical attributes, not for '{attr}'.")
        values = [value for group in groups for value in group]
        if len(values) != len(set(values)):
            raise ValueError(f"Groups of '{attr}' are not disjoint.")


def conflate_pair(
    gdf1: gpd.GeoDataFrame,
    gdf2: gpd.GeoDataFrame,
    h3_res: int,
    model_path: Path,
    matching_results_path: Path,
    attribute_mapping: bool,
    attributes: dict[str, str],
    attribute_groups: dict[str, list[list]] | None = None,
) -> gpd.GeoDataFrame:
    logger.info("(1) Spatially aligning datasets...")
    gdf2["geometry"] = correct_local_shift(gdf1, gdf2.copy(), h3_res)

    if matching_results_path.exists():
        logger.info("Loading matching results. Skipping (2)-(4).")
        pairs_w_pred = pd.read_parquet(matching_results_path)
        pairs_w_pred = _load_wkb_geometries(pairs_w_pred, crs=gdf1.crs)
    else:
        logger.info("(2) Determining candidate pairs...")
        pairs = determine_candidate_pairs(gdf1, gdf2)
        logger.info(f"Number of candidate pairs: {len(pairs)}")

        logger.info("(3) Calculating matching features...")
        pairs_w_fts = calculate_matching_features(gdf1, gdf2, pairs)

        logger.info("(4) Estimating matching relationships...")
        pairs_w_pred = predict_match(model_path, pairs_w_fts)
        pairs_w_pred.to_parquet(matching_results_path, index=False)
        logger.info(f"Share of matching pairs: {pairs_w_pred['match'].mean():.2%}")


    logger.info("(5) Merging data...")
    conflated_buildings = block_wise_merge(gdf1, gdf2, pairs_w_pred, attribute_mapping, attributes, attribute_groups)
    n_added_buildings = len(conflated_buildings) - len(gdf1)
    logger.info(f"Added buildings during conflation stage: +{n_added_buildings} ({n_added_buildings / len(gdf1):.2%})")

    if attribute_mapping:
        for attr in attributes:
            added = conflated_buildings[f"{attr}_merged"].notna()
            logger.info(f"Added {attr} information during conflation stage: +{added.sum()} ({added.mean():.2%})")

    return conflated_buildings


def _generate_unique_id(gdf: gpd.GeoDataFrame, db_version: str) -> gpd.GeoDataFrame:
    gdf = gdf.reset_index(names="id_source")
    gdf["id"] = (
        "v" + str(db_version) + "-" +
        gdf["LAU_ID"] + "-" +
        gdf.groupby("LAU_ID").cumcount().astype(str)
    )

    return gdf


def _generate_block_id(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    blocks = groupby_apply(gdf.copy(), "LAU_ID", generate_blocks, tolerance=0.25)
    block_mapping = blocks_id_mapping(blocks)
    gdf["block_id"] = gdf.index.map(block_mapping)

    return gdf


def _check_column_types(region_id: str, datasets: list[str], data_dirs: list[str]) -> None:
    """
    Raises an error if a column has conflicting types (e.g. number and text) across datasets.
    Otherwise, the conflated data could not be written to parquet after all computations are done.
    """
    paths = {name: Path(data_dir, f"{region_id}.parquet") for name, data_dir in zip(datasets, data_dirs)}
    paths = {name: path for name, path in paths.items() if path.exists()}
    types = {name: {field.name: _type_family(field.type) for field in pq.read_schema(path)} for name, path in paths.items()}

    conflicts = []
    for column in sorted(set().union(*types.values())):
        families = {name: columns[column] for name, columns in types.items() if column in columns}
        if len(set(families.values())) > 1:
            # Empty columns are compatible with any type
            families = {name: family for name, family in families.items() if not _is_empty(paths[name], column)}
        if len(set(families.values())) > 1:
            conflicts.append(f"{column}: {families}")

    if conflicts:
        raise ValueError("Columns with conflicting types across datasets:\n" + "\n".join(conflicts))


def _type_family(dtype: pa.DataType) -> str:
    """Groups types that can be combined in one column, ignoring e.g. precision, string size and categoricals."""
    if pa.types.is_dictionary(dtype):
        dtype = dtype.value_type
    if pa.types.is_integer(dtype) or pa.types.is_floating(dtype) or pa.types.is_boolean(dtype):
        return "number"
    return str(dtype).split("<")[0].split("[")[0].removeprefix("large_")


def _is_empty(path: Path, column: str) -> bool:
    values = pq.read_table(path, columns=[column])[column]
    return values.null_count == len(values)


def _get_first_existing_parquet(region_id: str, data_dirs: list[str]) -> tuple[int, gpd.GeoDataFrame]:
    for i, data_dir in enumerate(data_dirs):
        path = Path(data_dir, f"{region_id}.parquet")
        if path.exists():
            gdf = gpd.read_parquet(path).set_index("id")
            return i, gdf

    return None, None


def _load_wkb_geometries(df: pd.DataFrame, crs: str) -> gpd.GeoDataFrame:
    gdf = gpd.GeoDataFrame(df)
    gdf["geometry_existing"] = gpd.GeoSeries.from_wkb(gdf["geometry_existing"], crs=crs)
    gdf["geometry_new"] = gpd.GeoSeries.from_wkb(gdf["geometry_new"], crs=crs)
    gdf["block_geometry_existing"] = gpd.GeoSeries.from_wkb(gdf["block_geometry_existing"], crs=crs)
    gdf["block_geometry_new"] = gpd.GeoSeries.from_wkb(gdf["block_geometry_new"], crs=crs)

    return gdf