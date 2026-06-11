"""Recompute global vascular-plant mismatch scores from rounded-filtered grid metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from region_labels import label_region
except Exception:  # pragma: no cover - cloud fallback
    def label_region(lon: float, lat: float, taxon_label: str = "vascular_plants") -> str:
        return "Unlabelled region"


SCENARIOS = [
    ("ssp245_2041_2060", "SSP2-4.5", "2041-2060", "climate_exposure_1deg_ensemble_5gcm_ssp245_2041_2060.csv"),
    ("ssp245_2061_2080", "SSP2-4.5", "2061-2080", "climate_exposure_1deg_ensemble_5gcm_ssp245_2061_2080.csv"),
    ("ssp585_2041_2060", "SSP5-8.5", "2041-2060", "climate_exposure_1deg_ensemble_5gcm_ssp585_2041_2060.csv"),
    ("ssp585_2061_2080", "SSP5-8.5", "2061-2080", "climate_exposure_1deg_ensemble_5gcm_ssp585_2061_2080.csv"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", required=True, help="Rounded-filtered vascular plant grid metrics CSV.")
    parser.add_argument("--wdpa", required=True, help="1-degree protected-area coverage CSV.")
    parser.add_argument("--climate-dir", required=True, help="Directory containing 5-GCM ensemble climate exposure CSVs.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--suffix", default="rounded_filtered")
    return parser.parse_args()


def percentile(series: pd.Series) -> pd.Series:
    return series.rank(method="average", pct=True)


def add_residual_sampling_gap(data: pd.DataFrame, bins: int = 100) -> pd.DataFrame:
    data = data.copy()
    data["log10_records"] = np.log10(data["records"] + 1)
    data["log10_species"] = np.log10(data["species_observed"] + 1)
    unique_values = data["log10_species"].nunique()
    q = min(bins, unique_values)
    if q < 2:
        data["expected_log10_records_given_richness"] = data["log10_records"].median()
    else:
        richness_bin = pd.qcut(data["log10_species"], q=q, duplicates="drop")
        data["expected_log10_records_given_richness"] = data.groupby(richness_bin, observed=False)[
            "log10_records"
        ].transform("median")
    data["sampling_gap_residual"] = data["expected_log10_records_given_richness"] - data["log10_records"]
    data["sampling_gap_residual_percentile"] = percentile(data["sampling_gap_residual"])
    return data


def score_scenario(grid: pd.DataFrame, wdpa: pd.DataFrame, climate: pd.DataFrame) -> pd.DataFrame:
    keep_grid = [
        "lon_bin",
        "lat_bin",
        "cell_id",
        "records",
        "species_observed",
        "datasets",
        "records_per_species",
        "sampling_intensity_index",
    ]
    data = grid[[column for column in keep_grid if column in grid.columns]].copy()
    data = data.merge(wdpa[["lon_bin", "lat_bin", "protected_fraction"]], on=["lon_bin", "lat_bin"], how="left")
    data = data.merge(climate[["lon_bin", "lat_bin", "climate_exposure"]], on=["lon_bin", "lat_bin"], how="left")
    data["protected_fraction"] = data["protected_fraction"].fillna(0)
    data = data[data["climate_exposure"].notna()].copy()

    data["species_percentile"] = percentile(data["species_observed"])
    data["climate_exposure_percentile"] = percentile(data["climate_exposure"])
    data = add_residual_sampling_gap(data)
    data["richness_component"] = data["species_percentile"]
    data["climate_component"] = data["climate_exposure_percentile"]
    data["protection_gap_component"] = 1 - data["protected_fraction"].clip(0, 1)
    data["sampling_gap_component"] = data["sampling_gap_residual_percentile"]
    data["global_mismatch_score"] = (
        data["richness_component"]
        + data["climate_component"]
        + data["protection_gap_component"]
        + data["sampling_gap_component"]
    ) / 4
    data["global_mismatch_score_percentile"] = percentile(data["global_mismatch_score"])
    data["top_1pct_mismatch"] = data["global_mismatch_score_percentile"] >= 0.99
    data["top_5pct_mismatch"] = data["global_mismatch_score_percentile"] >= 0.95
    data["region"] = [label_region(lon, lat, "vascular_plants") for lon, lat in zip(data["lon_bin"], data["lat_bin"])]
    return data.sort_values("global_mismatch_score", ascending=False)


def main() -> None:
    args = parse_args()
    grid_path = Path(args.grid)
    wdpa_path = Path(args.wdpa)
    climate_dir = Path(args.climate_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grid = pd.read_csv(grid_path)
    wdpa = pd.read_csv(wdpa_path)
    all_frames = []
    scenario_rows = []
    columns = [
        "scenario_key",
        "ssp",
        "period",
        "lon_bin",
        "lat_bin",
        "cell_id",
        "region",
        "records",
        "species_observed",
        "datasets",
        "protected_fraction",
        "climate_exposure",
        "species_percentile",
        "climate_exposure_percentile",
        "sampling_gap_residual",
        "sampling_gap_residual_percentile",
        "richness_component",
        "climate_component",
        "protection_gap_component",
        "sampling_gap_component",
        "global_mismatch_score",
        "global_mismatch_score_percentile",
        "top_1pct_mismatch",
        "top_5pct_mismatch",
    ]

    for scenario_key, ssp, period, climate_name in SCENARIOS:
        climate_path = climate_dir / climate_name
        if not climate_path.exists():
            raise FileNotFoundError(climate_path)
        climate = pd.read_csv(climate_path)
        scored = score_scenario(grid, wdpa, climate)
        scored["scenario_key"] = scenario_key
        scored["ssp"] = ssp
        scored["period"] = period
        scored_out = out_dir / f"vascular_plants_global_mismatch_scores_{scenario_key}_{args.suffix}.csv"
        scored[columns].to_csv(scored_out, index=False)
        all_frames.append(scored[columns])
        scenario_rows.append(
            {
                "scenario_key": scenario_key,
                "ssp": ssp,
                "period": period,
                "valid_cells": len(scored),
                "top_1pct_cells": int(scored["top_1pct_mismatch"].sum()),
                "top_5pct_cells": int(scored["top_5pct_mismatch"].sum()),
                "median_score": float(scored["global_mismatch_score"].median()),
                "max_score": float(scored["global_mismatch_score"].max()),
                "top_region": str(scored.iloc[0]["region"]) if len(scored) else "",
            }
        )

    all_scores = pd.concat(all_frames, ignore_index=True)
    all_out = out_dir / f"vascular_plants_global_mismatch_scores_all_{args.suffix}.csv"
    all_scores.to_csv(all_out, index=False)

    cell_summary = (
        all_scores.groupby(["cell_id", "lon_bin", "lat_bin", "region"], dropna=False)
        .agg(
            scenarios_present=("scenario_key", "nunique"),
            scenarios_top_1pct=("top_1pct_mismatch", "sum"),
            scenarios_top_5pct=("top_5pct_mismatch", "sum"),
            records=("records", "median"),
            species_observed=("species_observed", "median"),
            median_mismatch_score=("global_mismatch_score", "median"),
            max_mismatch_score=("global_mismatch_score", "max"),
            median_sampling_gap_percentile=("sampling_gap_residual_percentile", "median"),
            median_climate_exposure_percentile=("climate_exposure_percentile", "median"),
            median_protected_fraction=("protected_fraction", "median"),
        )
        .reset_index()
        .sort_values(["scenarios_top_1pct", "median_mismatch_score"], ascending=False)
    )
    cell_out = out_dir / f"vascular_plants_global_mismatch_cell_stability_{args.suffix}.csv"
    cell_summary.to_csv(cell_out, index=False)

    region_summary = (
        cell_summary[cell_summary["scenarios_top_5pct"] > 0]
        .groupby("region", dropna=False)
        .agg(
            top_5pct_cells=("cell_id", "nunique"),
            top_1pct_cells=("scenarios_top_1pct", lambda values: int((values > 0).sum())),
            median_mismatch_score=("median_mismatch_score", "median"),
            max_mismatch_score=("max_mismatch_score", "max"),
            median_species_observed=("species_observed", "median"),
            median_sampling_gap_percentile=("median_sampling_gap_percentile", "median"),
            median_climate_exposure_percentile=("median_climate_exposure_percentile", "median"),
            median_protected_fraction=("median_protected_fraction", "median"),
        )
        .reset_index()
        .sort_values(["top_1pct_cells", "top_5pct_cells", "max_mismatch_score"], ascending=False)
    )
    region_out = out_dir / f"vascular_plants_global_mismatch_region_summary_{args.suffix}.csv"
    region_summary.to_csv(region_out, index=False)

    scenario_df = pd.DataFrame(scenario_rows)
    scenario_out = out_dir / f"vascular_plants_global_mismatch_scenario_summary_{args.suffix}.csv"
    scenario_df.to_csv(scenario_out, index=False)

    report = out_dir / f"vascular_plants_global_mismatch_score_report_{args.suffix}.md"
    lines = [
        f"# Global Vascular-Plant Continuous Mismatch Scores ({args.suffix})",
        "",
        f"Input adjusted grid: `{grid_path}`",
        f"WDPA coverage: `{wdpa_path}`",
        f"Climate directory: `{climate_dir}`",
        "",
        "## Scenario Summary",
        "",
        "```csv",
        scenario_df.to_csv(index=False).strip(),
        "```",
        "",
        "## Top Regions Among Top-5% Mismatch Cells",
        "",
        "```csv",
        region_summary.head(30).to_csv(index=False).strip(),
        "```",
        "",
        "## Top Cells",
        "",
        "```csv",
        cell_summary.head(30).to_csv(index=False).strip(),
        "```",
        "",
        "## Outputs",
        "",
        f"- `{all_out}`",
        f"- `{cell_out}`",
        f"- `{region_out}`",
        f"- `{scenario_out}`",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
