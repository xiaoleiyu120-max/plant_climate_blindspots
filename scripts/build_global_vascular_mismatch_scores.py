"""Build continuous global vascular-plant mismatch scores.

The family-scale binary candidate rule is too strict for the global vascular
plant layer because documented richness and raw sampling intensity are strongly
positively correlated. This script uses a residual sampling-gap component:
records are compared with the median record count among cells with similar
documented richness.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from region_labels import label_region


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"
REPORT_DIR = PROJECT_ROOT / "reports"

SCENARIOS = [
    ("ssp245_2041_2060", "SSP2-4.5", "2041-2060"),
    ("ssp245_2061_2080", "SSP2-4.5", "2061-2080"),
    ("ssp585_2041_2060", "SSP5-8.5", "2041-2060"),
    ("ssp585_2061_2080", "SSP5-8.5", "2061-2080"),
]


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


def score_scenario(data: pd.DataFrame) -> pd.DataFrame:
    data = data[data["climate_exposure"].notna()].copy()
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
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    processed_dir = Path(config["local_data_dir"]) / "processed"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    scored_frames = []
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

    for scenario_key, ssp, period in SCENARIOS:
        metrics_path = processed_dir / f"vascular_plants_ensemble_5gcm_{scenario_key}_climate_blindspot_metrics.csv"
        data = pd.read_csv(metrics_path)
        scored = score_scenario(data)
        scored["scenario_key"] = scenario_key
        scored["ssp"] = ssp
        scored["period"] = period
        scored_out = processed_dir / f"vascular_plants_global_mismatch_scores_{scenario_key}.csv"
        scored[columns].to_csv(scored_out, index=False)
        scored_frames.append(scored[columns])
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

    all_scores = pd.concat(scored_frames, ignore_index=True)
    all_out = processed_dir / "vascular_plants_global_mismatch_scores_all.csv"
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
    cell_out = processed_dir / "vascular_plants_global_mismatch_cell_stability.csv"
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
    region_out = processed_dir / "vascular_plants_global_mismatch_region_summary.csv"
    region_summary.to_csv(region_out, index=False)

    scenario_df = pd.DataFrame(scenario_rows)
    scenario_out = processed_dir / "vascular_plants_global_mismatch_scenario_summary.csv"
    scenario_df.to_csv(scenario_out, index=False)

    report = REPORT_DIR / "vascular_plants_global_mismatch_score_report.md"
    lines = [
        "# Global Vascular-Plant Continuous Mismatch Scores",
        "",
        "The family-scale binary candidate rule produced no default global vascular-plant candidate cells. This report uses a continuous score with a residual sampling-gap component.",
        "",
        "## Score Definition",
        "",
        "```text",
        "global_mismatch_score = mean(",
        "  documented richness percentile,",
        "  climate exposure percentile,",
        "  1 - protected-area fraction,",
        "  residual sampling-gap percentile",
        ")",
        "```",
        "",
        "Residual sampling gap is calculated as the difference between the median log10(records + 1) among cells with similar documented richness and the observed log10(records + 1). Positive residuals indicate fewer records than expected for the documented richness level.",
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
        region_summary.head(20).to_csv(index=False).strip(),
        "```",
        "",
        "## Top Cells",
        "",
        "```csv",
        cell_summary.head(25).to_csv(index=False).strip(),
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
