"""Compare original and rounded-filtered global vascular-plant mismatch outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORT_DIR = PROJECT_ROOT / "reports"


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    processed_dir = Path(config["local_data_dir"]) / "processed"
    adjusted_dir = Path(config.get("rounded_filter_output_dir", Path(config["local_data_dir"]) / "adjusted_output"))

    original_cell = pd.read_csv(processed_dir / "vascular_plants_global_mismatch_cell_stability.csv")
    adjusted_cell = pd.read_csv(adjusted_dir / "vascular_plants_global_mismatch_cell_stability_rounded_filtered.csv")
    original_region = pd.read_csv(processed_dir / "vascular_plants_global_mismatch_region_summary.csv")
    adjusted_region = pd.read_csv(adjusted_dir / "vascular_plants_global_mismatch_region_summary_rounded_filtered.csv")
    original_scenario = pd.read_csv(processed_dir / "vascular_plants_global_mismatch_scenario_summary.csv")
    adjusted_scenario = pd.read_csv(adjusted_dir / "vascular_plants_global_mismatch_scenario_summary_rounded_filtered.csv")
    filter_summary = pd.read_csv(adjusted_dir / "vascular_plants_rounded_filter_summary.csv")

    rows = []
    for threshold, column in [("top_1pct", "scenarios_top_1pct"), ("top_5pct", "scenarios_top_5pct")]:
        original_set = set(original_cell.loc[pd.to_numeric(original_cell[column], errors="coerce") > 0, "cell_id"].astype(str))
        adjusted_set = set(adjusted_cell.loc[pd.to_numeric(adjusted_cell[column], errors="coerce") > 0, "cell_id"].astype(str))
        rows.append(
            {
                "threshold": threshold,
                "original_cells": len(original_set),
                "rounded_filtered_cells": len(adjusted_set),
                "shared_cells": len(original_set & adjusted_set),
                "lost_after_filter": len(original_set - adjusted_set),
                "gained_after_filter": len(adjusted_set - original_set),
                "jaccard_similarity": jaccard(original_set, adjusted_set),
            }
        )
    cell_overlap = pd.DataFrame(rows)

    scenario_compare = original_scenario.merge(
        adjusted_scenario,
        on=["scenario_key", "ssp", "period"],
        how="outer",
        suffixes=("_original", "_rounded_filtered"),
    )
    for column in ["valid_cells", "top_1pct_cells", "top_5pct_cells", "median_score", "max_score"]:
        if f"{column}_original" in scenario_compare and f"{column}_rounded_filtered" in scenario_compare:
            scenario_compare[f"{column}_delta"] = (
                scenario_compare[f"{column}_rounded_filtered"] - scenario_compare[f"{column}_original"]
            )

    region_compare = original_region.merge(
        adjusted_region,
        on="region",
        how="outer",
        suffixes=("_original", "_rounded_filtered"),
    ).fillna(0)
    for column in ["top_5pct_cells", "top_1pct_cells", "median_mismatch_score", "median_species_observed"]:
        region_compare[f"{column}_delta"] = (
            pd.to_numeric(region_compare[f"{column}_rounded_filtered"], errors="coerce")
            - pd.to_numeric(region_compare[f"{column}_original"], errors="coerce")
        )
    region_compare = region_compare.sort_values(
        ["top_1pct_cells_rounded_filtered", "top_5pct_cells_rounded_filtered"],
        ascending=False,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    cell_overlap_out = RESULTS_DIR / "global_mismatch_original_vs_rounded_filtered_cell_overlap.csv"
    scenario_out = RESULTS_DIR / "global_mismatch_original_vs_rounded_filtered_scenario_compare.csv"
    region_out = RESULTS_DIR / "global_mismatch_original_vs_rounded_filtered_region_compare.csv"
    filter_out = RESULTS_DIR / "global_vascular_rounded_filter_summary.csv"
    top_regions_out = RESULTS_DIR / "global_mismatch_original_vs_rounded_filtered_top_regions.csv"
    cell_overlap.to_csv(cell_overlap_out, index=False)
    scenario_compare.to_csv(scenario_out, index=False)
    region_compare.to_csv(region_out, index=False)
    filter_summary.to_csv(filter_out, index=False)
    region_compare.head(50).to_csv(top_regions_out, index=False)

    summary = filter_summary.iloc[0].to_dict()
    report = REPORT_DIR / "global_original_vs_rounded_filtered_comparison.md"
    lines = [
        "# Original vs Rounded-Filtered Global Vascular-Plant Mismatch",
        "",
        "## Rounded-Coordinate Filter Summary",
        "",
        f"- QC records before rounded-coordinate filtering: {int(summary['qc_records_before_filter']):,}",
        f"- Suspicious rounded coordinates: {int(summary['suspicious_rounded_coords']):,}",
        f"- Records in suspicious rounded coordinates: {int(float(summary['records_in_suspicious_coords'])):,}",
        f"- QC records after rounded-coordinate filtering: {int(summary['qc_records_after_filter']):,}",
        f"- Occupied cells before filtering: {int(summary['occupied_cells_before_filter']):,}",
        f"- Occupied cells after filtering: {int(summary['occupied_cells_after_filter']):,}",
        "",
        "## Cell Overlap",
        "",
        "```csv",
        cell_overlap.to_csv(index=False).strip(),
        "```",
        "",
        "## Scenario Comparison",
        "",
        "```csv",
        scenario_compare.to_csv(index=False).strip(),
        "```",
        "",
        "## Top Rounded-Filtered Regions With Original Comparison",
        "",
        "```csv",
        region_compare.head(30).to_csv(index=False).strip(),
        "```",
        "",
        "## Outputs",
        "",
        f"- `{cell_overlap_out}`",
        f"- `{scenario_out}`",
        f"- `{region_out}`",
        f"- `{filter_out}`",
        f"- `{top_regions_out}`",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
