import json
import logging

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from conflation.geoutil import generate_blocks, generate_blocks_from_ids, blocks_id_mapping, iou, dissolve_geometries_of_m_n_matches, groupby_apply

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


def _weighted_mean(group: pd.DataFrame, column: str) -> float:
    """Average weighted by intersection area."""
    return (group[column] * group["area_int"]).sum() / group["area_int"].sum()


def _dominant(group: pd.DataFrame, column: str) -> object:
    """Value with the largest cumulative intersection area. Ties go to the first value in sort order."""
    return group.groupby(column, observed=True)["area_int"].sum().idxmax()


def _collect(group: pd.DataFrame, column: str) -> str:
    """All values as a JSON object {source building id: value}; JSON text values are nested, not escaped.

    For columns that cannot be averaged or voted on, such as provenance or extra-attribute JSON.
    """
    def load(value: object) -> object:
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return value

    return json.dumps({str(i): load(v) for i, v in zip(group["building_id_2"], group[column])}, default=str)


AGGREGATIONS = {
    "weighted_mean": _weighted_mean,
    "dominant": _dominant,
    "collect": _collect,
}


def block_wise_merge(
    existing_buildings: gpd.GeoDataFrame,
    new_buildings: gpd.GeoDataFrame,
    candidate_pairs: pd.DataFrame,
    attribute_mapping: bool,
    attributes: dict[str, str],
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
        existing_buildings = _merge_attributes_by_intersection(existing_buildings, new_buildings, matching_block_pairs, attributes)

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
      - Confidence scores based on IoU and intersection-over-area (IoA)
      - A list of contributing source building IDs
    """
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
        gdf1 = _merge_attribute(gdf1, gdf2, intersections_matching, attr, AGGREGATIONS[aggregation])

    return gdf1


def _merge_attribute(
    gdf1: gpd.GeoDataFrame,
    gdf2: gpd.GeoDataFrame,
    mapping: pd.DataFrame,
    attr: str,
    agg_func: callable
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

    def _group_ioa_and_iou(
        mapping: gpd.GeoDataFrame,
        gdf1: gpd.GeoDataFrame,
        gdf2: gpd.GeoDataFrame,
    ) -> tuple:
        """
        Returns the intersection-over-area (IoA) and the intersection-over-union (IoU) of the group.
        Robust to overlapping polygons.
        """
        # Union of the intersection geometries per existing building -> numerator
        intersection_union = mapping.dissolve(by="building_id_1").geometry
        numerator_area = intersection_union.area

        # unit_ioa = numerator / existing building area
        existing_area = gdf1.geometry.area
        unit_ioa = numerator_area / numerator_area.index.map(existing_area)

        # unit_iou denominator = area of union(existing building + all matched new).
        # Dissolve the matched new geometries per existing building,
        # then union each group's new-geometry with its existing geometry elementwise.
        new_geoms = gdf2.geometry
        matched_new = gpd.GeoDataFrame(
            {"building_id_1": mapping["building_id_1"].to_numpy()},
            geometry=gpd.GeoSeries(mapping["building_id_2"].map(new_geoms).to_numpy(), crs=gdf1.crs),
            crs=gdf1.crs,
        )
        new_union = matched_new.dissolve(by="building_id_1").geometry

        existing_for_groups = gpd.GeoSeries(
            [gdf1.geometry.loc[i] for i in new_union.index], index=new_union.index, crs=gdf1.crs
        )
        denom_union = existing_for_groups.union(new_union, align=True)
        unit_iou = numerator_area / denom_union.area

        return unit_ioa, unit_iou

    logger.info(f"Merging attribute '{attr}'...")

    mapping = mapping[~mapping[attr].isna()]

    if mapping.empty:
        for suffix in ["source_ids", "merged", "confidence", "unit_ioa", "unit_iou"]:
            gdf1[f"{attr}_{suffix}"] = pd.NA
        return gdf1

    # Only consider intersecting buildings that increase the IoU
    mapping = _argmax_iou(mapping)

    # Dissolve geometries of m:n matches
    aggregated_matches = dissolve_geometries_of_m_n_matches(mapping, gdf1, gdf2)
    aggregated_matches["iou"] = iou(aggregated_matches["geometry_1"], aggregated_matches["geometry_2"])

    # (1) Aggregate attributes, (2) track source IDs, and (3) calculate confidence scores
    gdf1[f"{attr}_merged"] = mapping.groupby("building_id_1").apply(lambda g: agg_func(g, attr))
    gdf1[f"{attr}_source_ids"] = mapping.groupby("building_id_1")["building_id_2"].apply(list)
    gdf1[f"{attr}_confidence"] = aggregated_matches[["ids_1", "iou"]].explode("ids_1").set_index("ids_1")["iou"]
    unit_ioa, unit_iou = _group_ioa_and_iou(mapping, gdf1, gdf2)
    gdf1[f"{attr}_unit_ioa"] = unit_ioa
    gdf1[f"{attr}_unit_iou"] = unit_iou

    return gdf1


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
