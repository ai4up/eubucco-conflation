import logging

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from conflation.geoutil import generate_blocks, generate_blocks_from_ids, blocks_id_mapping, iou, groupby_apply

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


# Aggregations operate on all intersecting building pairs at once and return one value
# per existing building, indexed by `building_id_1`.

def _weighted_mean(mapping: pd.DataFrame, column: str) -> pd.Series:
    """Average weighted by intersection area."""
    weighted = (mapping[column].astype(float) * mapping["area_int"]).groupby(mapping["building_id_1"]).sum()
    return weighted / mapping.groupby("building_id_1")["area_int"].sum()


def _dominant(mapping: pd.DataFrame, column: str) -> pd.Series:
    """Value with the largest cumulative intersection area. Ties go to the first value in sort order."""
    area = mapping.groupby(["building_id_1", column], observed=True)["area_int"].sum().reset_index()
    # Stable sort keeps the value order from groupby for ties
    area = area.sort_values(["building_id_1", "area_int"], ascending=[True, False], kind="mergesort")
    return area.drop_duplicates("building_id_1").set_index("building_id_1")[column]


AGGREGATIONS = {
    "weighted_mean": _weighted_mean,
    "dominant": _dominant,
}

# Aggregations of numerical values report the range of source values as uncertainty,
# all others the intersection over area of the sources sharing the merged (dominant) value.
NUMERICAL_AGGREGATIONS = {"weighted_mean"}

# Suffixes of the columns added per merged attribute
MERGE_SUFFIXES = ["merged", "source_ids", "source_values", "confidence", "confidence_group", "confidence_lower", "confidence_upper"]


def _merge_suffixes(aggregation: str, grouped: bool = False) -> list[str]:
    if aggregation in NUMERICAL_AGGREGATIONS:
        uncertainty = ["confidence_lower", "confidence_upper"]
    else:
        uncertainty = ["confidence", "confidence_group"] if grouped else ["confidence"]
    return ["merged", "source_ids", "source_values", *uncertainty]


def block_wise_merge(
    existing_buildings: gpd.GeoDataFrame,
    new_buildings: gpd.GeoDataFrame,
    candidate_pairs: pd.DataFrame,
    attribute_mapping: bool,
    attributes: dict[str, str],
    attribute_groups: dict[str, list[list]] | None = None,
) -> gpd.GeoDataFrame:
    """
    Merges existing and new buildings at the block level based on matching results.
    """
    if "block_id_existing" in candidate_pairs.columns and "block_id_new" in candidate_pairs.columns:
        existing_blocks = generate_blocks_from_ids(candidate_pairs, 0.25, "block_id_existing", "id_existing", "geometry_existing")
        new_blocks = generate_blocks_from_ids(candidate_pairs, 0.25, "block_id_new", "id_new", "geometry_new")
    else:
        existing_blocks = groupby_apply(existing_buildings.copy(), "LAU_ID", generate_blocks, tolerance=0.25)
        new_blocks = groupby_apply(new_buildings.copy(), "LAU_ID", generate_blocks, tolerance=0.25)

    existing_block_mapping = blocks_id_mapping(existing_blocks)
    new_block_mapping = blocks_id_mapping(new_blocks)

    existing_buildings["block_id"] = existing_buildings.index.map(existing_block_mapping)
    new_buildings["block_id"] = new_buildings.index.map(new_block_mapping)

    candidate_pairs["block_id_existing"] = candidate_pairs["id_existing"].map(existing_block_mapping)
    candidate_pairs["block_id_new"] = candidate_pairs["id_new"].map(new_block_mapping)

    # Block-wise attribute mapping
    if attribute_mapping:
        matching_block_pairs = candidate_pairs[candidate_pairs["match"]][["block_id_existing", "block_id_new"]].drop_duplicates()
        existing_buildings["matching_confidence"] = existing_buildings["block_id"].map(_block_iou(existing_blocks, new_blocks, matching_block_pairs))
        existing_buildings = _merge_attributes_by_intersection(existing_buildings, new_buildings, matching_block_pairs, attributes, attribute_groups)

    # Block-wise spatial merge
    matched_blocks = candidate_pairs[candidate_pairs["match"]]["block_id_new"]
    non_matching = new_buildings[~new_buildings["block_id"].isin(matched_blocks)]
    conflated = pd.concat([existing_buildings, non_matching])

    return conflated


def _merge_attributes_by_intersection(
    gdf1: gpd.GeoDataFrame,
    gdf2: gpd.GeoDataFrame,
    matching_pairs: pd.DataFrame,
    attributes: dict[str, str],
    attribute_groups: dict[str, list[list]] | None = None,
) -> gpd.GeoDataFrame:
    """
    Merges attributes from new buildings (gdf2) into existing buildings (gdf1)
    based on geometric intersection, considering only building pairs within
    matching block pairs.

    For each attribute, only the subset of intersecting new buildings that
    maximizes the intersection-over-union (IoU) with the existing building is used.
    This improves robustness to spatial noise and overlapping geometries.

    The attributes to merge and how to aggregate them are given by `attributes`, which maps
    column names to aggregation names (see AGGREGATIONS).

    For each attribute, the function also records:
      - The IDs and values of the contributing source buildings
      - The uncertainty of the merged value: for numerical aggregations, the range of
        source values (`confidence_lower`, `confidence_upper`); otherwise, the
        intersection over area of the existing building and the source buildings that
        share the merged value (`confidence`)
      - For attributes in `attribute_groups`, which maps column names to lists of disjoint
        value groups: the intersection over area of the source buildings whose value is in
        the same group as the merged value (`confidence_group`). Values not listed form a
        group of their own.
    """
    attribute_groups = attribute_groups or {}
    gdf1_tmp = gdf1[["block_id", "geometry"]].reset_index(names="building_id")
    gdf1_tmp["area"] = gdf1_tmp.area

    # Ensure consistent schema of input datasets
    for attr in attributes:
        if attr not in gdf2.columns:
            logger.warning(f"Attribute '{attr}' not found in new dataset, treating it as missing.")
            gdf2[attr] = pd.NA

    gdf2_tmp = gdf2[["block_id", "geometry", *attributes]].reset_index(names="building_id")
    gdf2_tmp["area"] = gdf2_tmp.area

    # Determine intersecting building pairs
    intersections = gpd.overlay(gdf1_tmp, gdf2_tmp, how="intersection")
    intersections["area_int"] = intersections.geometry.area
    intersections["int_ratio"] = intersections["area_int"] / (intersections["area_2"] - intersections["area_int"]).clip(lower=0)  # Prevent division by negative area

    # Only merge attributes between matching blocks
    intersections_matching = intersections.merge(
        matching_pairs,
        how="inner",
        left_on=["block_id_1", "block_id_2"],
        right_on=["block_id_existing", "block_id_new"]
    )

    for attr, aggregation in attributes.items():
        gdf1 = _merge_attribute(gdf1, intersections_matching, attr, aggregation, attribute_groups.get(attr))

    return gdf1


def _merge_attribute(
    gdf1: gpd.GeoDataFrame,
    mapping: pd.DataFrame,
    attr: str,
    aggregation: str,
    groups: list[list] | None = None,
) -> gpd.GeoDataFrame:
    def _argmax_iou(mapping: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Returns the subset of the group that maximizes a heuristic estimate of the intersection-over-union (IoU).
        The geometry is assumed to be topologically correct. Overlapping polygons will lead to incorrect IoU estimates.
        """
        if mapping.empty:
            return mapping

        # Single-row groups are always kept. Multi-row groups follow the greedy rule.
        m = mapping.sort_values(
            by=["building_id_1", "int_ratio"],
            ascending=[True, False],
            kind="mergesort",  # stable: preserves original order for int_ratio ties
        )

        gid = m["building_id_1"]
        area_int = m["area_int"].to_numpy(dtype=float)
        area_2 = m["area_2"].to_numpy(dtype=float)
        area_1 = m["area_1"].to_numpy(dtype=float)

        # First row of each (contiguous, sorted) group
        gid_vals = gid.to_numpy()
        is_new_group = np.empty(len(m), dtype=bool)
        is_new_group[0] = True
        is_new_group[1:] = gid_vals[1:] != gid_vals[:-1]

        # Within-group cumulative sums = global cumsum minus the running total at the group's start.
        c_int = np.cumsum(area_int)
        c_extra = np.cumsum(area_2 - area_int)
        base_int = pd.Series(np.where(is_new_group, c_int - area_int, np.nan)).ffill().to_numpy()
        base_extra = pd.Series(np.where(is_new_group, c_extra - (area_2 - area_int), np.nan)).ffill().to_numpy()
        cum_int = c_int - base_int
        cum_extra = c_extra - base_extra

        union = area_1 + cum_extra
        iou = cum_int / union

        # Running max of IoU over previous rows in the group (0.0 at each group start).
        cummax_incl = pd.Series(iou).groupby(gid.to_numpy()).cummax().to_numpy()
        prev_max = np.empty_like(iou)
        prev_max[0] = 0.0
        prev_max[1:] = cummax_incl[:-1]
        prev_max[is_new_group] = 0.0

        accepted = iou > prev_max

        # Keep the contiguous leading run of accepted rows per group. Once a row is
        # rejected, all later rows in that group are dropped. Cumulative product of
        # the 0/1 accept flag stays 1 only while every prior row was accepted.
        keep = pd.Series(accepted.astype(np.int64)).groupby(gid.to_numpy()).cumprod().to_numpy().astype(bool)

        return m[keep]

    logger.info(f"Merging attribute '{attr}'...")

    mapping = mapping[~mapping[attr].isna()]

    if mapping.empty:
        for suffix in _merge_suffixes(aggregation, grouped=groups is not None):
            gdf1[f"{attr}_{suffix}"] = pd.NA
        return gdf1

    # Only consider intersecting buildings that increase the IoU
    mapping = _argmax_iou(mapping)

    merged = AGGREGATIONS[aggregation](mapping, attr)
    by_building = mapping.groupby("building_id_1")

    gdf1[f"{attr}_merged"] = merged
    gdf1[f"{attr}_source_ids"] = by_building["building_id_2"].agg(list)
    gdf1[f"{attr}_source_values"] = by_building[attr].agg(list)

    if aggregation in NUMERICAL_AGGREGATIONS:
        gdf1[f"{attr}_confidence_lower"] = by_building[attr].min()
        gdf1[f"{attr}_confidence_upper"] = by_building[attr].max()
    else:
        values = mapping[attr].astype(object)
        merged_values = mapping["building_id_1"].map(merged).astype(object)
        gdf1[f"{attr}_confidence"] = _ioa_of_sources(mapping, values == merged_values)

        if groups is not None:
            # Represent each group by its first value; values not listed represent themselves
            representative = {value: group[0] for group in groups for value in group}
            source_groups = values.map(representative).fillna(values)
            merged_groups = merged_values.map(representative).fillna(merged_values)
            gdf1[f"{attr}_confidence_group"] = _ioa_of_sources(mapping, source_groups == merged_groups)

    return gdf1


def _ioa_of_sources(mapping: pd.DataFrame, selected: pd.Series) -> pd.Series:
    """
    Intersection over area of each existing building and its selected source buildings.
    Source buildings are deduplicated and hence assumed not to overlap, so the area of the
    union of their intersections equals the sum; clipping guards against residual overlaps.
    """
    ioa = (mapping["area_int"] / mapping["area_1"])[selected]
    return ioa.groupby(mapping["building_id_1"][selected]).sum().clip(upper=1.0)


def _block_iou(
    gdf1: gpd.GeoDataFrame,
    gdf2: gpd.GeoDataFrame,
    matching_pairs: pd.DataFrame
) -> gpd.GeoDataFrame:
    """For each existing block (gdf1), compute IoU with matching new blocks (gdf2)."""
    pairs = matching_pairs.merge(
        gdf2[["geometry"]], left_on="block_id_new", right_index=True
    )
    pairs = pairs.set_geometry("geometry", crs=gdf2.crs)
    matching_new_geoms = pairs.dissolve(by="block_id_existing").geometry
    existing_geoms = gdf1.loc[matching_new_geoms.index].geometry
    iou_values = iou(existing_geoms, matching_new_geoms)
    iou_series = pd.Series(iou_values.values, index=existing_geoms.index)

    return iou_series
