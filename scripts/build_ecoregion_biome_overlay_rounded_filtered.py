"""Overlay rounded-filtered global mismatch cells with RESOLVE ecoregions."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import box


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORT_DIR = PROJECT_ROOT / "reports"

ECO_COLUMNS = [
    "ECO_ID",
    "ECO_NAME",
    "BIOME_NUM",
    "BIOME_NAME",
    "REALM",
    "NNH",
    "NNH_NAME",
]


def make_cell_gdf(data: pd.DataFrame) -> gpd.GeoDataFrame:
    rows = []
    for row_id, (_, row) in enumerate(data.iterrows()):
        lon = float(row["lon_bin"])
        lat = float(row["lat_bin"])
        record = row.to_dict()
        record["__row_id"] = row_id
        record["geometry"] = box(lon, lat, lon + 1.0, lat + 1.0)
        rows.append(record)
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def dominant_ecoregion(cells: pd.DataFrame, ecoregions: gpd.GeoDataFrame) -> pd.DataFrame:
    if cells.empty:
        return cells.copy()

    cell_gdf = make_cell_gdf(cells)
    cell_eq = cell_gdf.to_crs("EPSG:6933")
    eco_eq = ecoregions[ECO_COLUMNS + ["geometry"]].to_crs("EPSG:6933").reset_index(drop=True)
    spatial_index = eco_eq.sindex

    dominant_rows = []
    for _, cell in cell_eq.iterrows():
        candidates = list(spatial_index.query(cell.geometry, predicate="intersects"))
        cell_area = float(cell.geometry.area)
        best: dict | None = None
        best_area = 0.0
        for candidate_idx in candidates:
            eco_row = eco_eq.iloc[int(candidate_idx)]
            try:
                area = float(cell.geometry.intersection(eco_row.geometry).area)
            except Exception:
                area = 0.0
            if area > best_area:
                best_area = area
                best = {column: eco_row[column] for column in ECO_COLUMNS}
        record = {"__row_id": int(cell["__row_id"])}
        if best is None:
            record.update({column: pd.NA for column in ECO_COLUMNS})
            record["ecoregion_overlap_area_m2"] = pd.NA
            record["dominant_ecoregion_fraction"] = pd.NA
        else:
            record.update(best)
            record["ecoregion_overlap_area_m2"] = best_area
            record["dominant_ecoregion_fraction"] = best_area / cell_area if cell_area else pd.NA
        dominant_rows.append(record)

    dominant = pd.DataFrame(dominant_rows)
    out = cell_gdf.drop(columns="geometry").merge(dominant, on="__row_id", how="left")
    return out.drop(columns="__row_id")


def summarize_global(global_overlay: pd.DataFrame) -> pd.DataFrame:
    return (
        global_overlay.groupby(["REALM", "BIOME_NAME", "ECO_NAME"], dropna=False)
        .agg(
            top_5pct_cells=("cell_id", "nunique"),
            top_1pct_cells=("scenarios_top_1pct", lambda values: int((pd.to_numeric(values, errors="coerce") > 0).sum())),
            median_mismatch_score=("median_mismatch_score", "median"),
            max_median_mismatch_score=("median_mismatch_score", "max"),
            median_species_observed=("species_observed", "median"),
            median_protected_fraction=("protected_fraction", "median"),
            median_dominant_fraction=("dominant_ecoregion_fraction", "median"),
        )
        .reset_index()
        .sort_values(["top_1pct_cells", "top_5pct_cells", "median_mismatch_score"], ascending=False)
    )


def summarize_global_biome(global_overlay: pd.DataFrame) -> pd.DataFrame:
    return (
        global_overlay.groupby(["REALM", "BIOME_NAME"], dropna=False)
        .agg(
            top_5pct_cells=("cell_id", "nunique"),
            top_1pct_cells=("scenarios_top_1pct", lambda values: int((pd.to_numeric(values, errors="coerce") > 0).sum())),
            ecoregions=("ECO_NAME", "nunique"),
            median_mismatch_score=("median_mismatch_score", "median"),
            median_species_observed=("species_observed", "median"),
            median_protected_fraction=("protected_fraction", "median"),
        )
        .reset_index()
        .sort_values(["top_1pct_cells", "top_5pct_cells", "median_mismatch_score"], ascending=False)
    )


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    ecoregions_path = Path(config["reuse_assets"]["ecoregions_2017"])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    ecoregions = gpd.read_file(ecoregions_path, columns=ECO_COLUMNS + ["geometry"])
    ecoregions = ecoregions[ecoregions.geometry.notna()].copy()
    if ecoregions.crs is None:
        ecoregions = ecoregions.set_crs("EPSG:4326")
    else:
        ecoregions = ecoregions.to_crs("EPSG:4326")

    global_cells = pd.read_csv(RESULTS_DIR / "global_vascular_mismatch_rounded_filtered_cells.csv")
    global_top5 = global_cells[pd.to_numeric(global_cells["scenarios_top_5pct"], errors="coerce") > 0].copy()
    global_overlay = dominant_ecoregion(global_top5, ecoregions)
    global_summary = summarize_global(global_overlay)
    global_biome_summary = summarize_global_biome(global_overlay)

    outputs = {
        "global_cells": RESULTS_DIR / "global_mismatch_ecoregion_overlay_cells_rounded_filtered.csv",
        "global_ecoregions": RESULTS_DIR / "global_mismatch_ecoregion_summary_rounded_filtered.csv",
        "global_biomes": RESULTS_DIR / "global_mismatch_biome_summary_rounded_filtered.csv",
    }
    global_overlay.to_csv(outputs["global_cells"], index=False)
    global_summary.to_csv(outputs["global_ecoregions"], index=False)
    global_biome_summary.to_csv(outputs["global_biomes"], index=False)

    global_summary.head(50).to_csv(RESULTS_DIR / "global_mismatch_top_ecoregions_rounded_filtered.csv", index=False)
    global_biome_summary.to_csv(RESULTS_DIR / "global_mismatch_biome_context_rounded_filtered.csv", index=False)

    report = REPORT_DIR / "ecoregion_biome_overlay_rounded_filtered_report.md"
    lines = [
        "# Rounded-Filtered Ecoregion And Biome Overlay",
        "",
        "Dominant ecoregion was assigned by intersecting each rounded-filtered 1-degree top-5% mismatch cell with RESOLVE Ecoregions 2017 and selecting the ecoregion with the largest equal-area overlap.",
        "",
        "## Rounded-filtered global vascular-plant top-5% mismatch cells: top ecoregions",
        "",
        "```csv",
        global_summary.head(25).to_csv(index=False).strip(),
        "```",
        "",
        "## Rounded-filtered global vascular-plant top-5% mismatch cells: top realm-biome combinations",
        "",
        "```csv",
        global_biome_summary.head(25).to_csv(index=False).strip(),
        "```",
        "",
        "## Outputs",
        "",
    ]
    lines.extend(f"- `{path}`" for path in outputs.values())
    lines.extend(
        [
            f"- `{RESULTS_DIR / 'global_mismatch_top_ecoregions_rounded_filtered.csv'}`",
            f"- `{RESULTS_DIR / 'global_mismatch_biome_context_rounded_filtered.csv'}`",
        ]
    )
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
