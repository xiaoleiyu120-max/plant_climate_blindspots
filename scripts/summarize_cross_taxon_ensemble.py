"""Summarize cross-taxon 5-GCM ensemble blindspot outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"
REPORT_DIR = PROJECT_ROOT / "reports"
RESULTS_DIR = PROJECT_ROOT / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taxa", default="orchidaceae:Orchidaceae,ericaceae:Ericaceae")
    return parser.parse_args()


def parse_taxa(text: str) -> list[tuple[str, str]]:
    pairs = []
    for item in text.split(","):
        label, display = item.split(":", 1)
        pairs.append((label.strip().lower(), display.strip()))
    return pairs


def main() -> None:
    args = parse_args()
    taxa = parse_taxa(args.taxa)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    processed_dir = Path(config["local_data_dir"]) / "processed"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    taxon_rows = []
    region_frames = []
    scenario_frames = []

    for taxon_label, taxon_display in taxa:
        candidates_path = processed_dir / f"{taxon_label}_ensemble_5gcm_candidate_climate_blindspots_all.csv"
        cell_path = processed_dir / f"{taxon_label}_ensemble_5gcm_cell_stability.csv"
        region_path = processed_dir / f"{taxon_label}_ensemble_5gcm_region_stability.csv"
        overlap_path = processed_dir / f"{taxon_label}_ensemble_5gcm_candidate_overlap.csv"
        grid_path = processed_dir / f"{taxon_label}_gbif_1deg_metrics_qc.csv"
        if taxon_label == "orchidaceae" and not grid_path.exists():
            grid_path = Path(config["reuse_assets"]["orchidaceae_qc_grid_metrics"])

        candidates = pd.read_csv(candidates_path)
        cells = pd.read_csv(cell_path)
        regions = pd.read_csv(region_path)
        overlap = pd.read_csv(overlap_path)
        grid = pd.read_csv(grid_path)
        non_self_overlap = overlap[overlap["scenario_a"] != overlap["scenario_b"]]

        taxon_rows.append(
            {
                "taxon_label": taxon_label,
                "taxon_display": taxon_display,
                "qc_grid_cells": len(grid),
                "qc_records": int(grid["records"].sum()),
                "grid_level_species_observed_sum": int(grid["species_observed"].sum()),
                "max_cell_species_observed": int(grid["species_observed"].max()),
                "occupied_climate_cells": int(candidates[["lon_bin", "lat_bin"]].drop_duplicates().shape[0]),
                "unique_candidate_cells": int(cells["cell_id"].nunique()),
                "stable_4of4_candidate_cells": int((cells["scenarios_present"] == 4).sum()),
                "stable_4of4_regions": int((regions["scenarios_present"] == 4).sum()),
                "min_pairwise_jaccard": float(non_self_overlap["jaccard"].min()),
                "max_pairwise_jaccard": float(non_self_overlap["jaccard"].max()),
            }
        )
        region_copy = regions.copy()
        region_copy.insert(0, "taxon_display", taxon_display)
        region_copy.insert(0, "taxon_label", taxon_label)
        region_frames.append(region_copy)

        scenario_summary = (
            candidates.groupby(["scenario_key", "ssp", "period"], dropna=False)
            .agg(
                candidate_cells=("cell_id", "nunique"),
                candidate_regions=("region", "nunique"),
                candidate_species_sum=("species_observed", "sum"),
                median_climate_exposure=("climate_exposure", "median"),
                median_protected_fraction=("protected_fraction", "median"),
            )
            .reset_index()
        )
        scenario_summary.insert(0, "taxon_display", taxon_display)
        scenario_summary.insert(0, "taxon_label", taxon_label)
        scenario_frames.append(scenario_summary)

    taxon_summary = pd.DataFrame(taxon_rows)
    region_summary = pd.concat(region_frames, ignore_index=True)
    scenario_summary = pd.concat(scenario_frames, ignore_index=True)

    taxon_out = RESULTS_DIR / "cross_taxon_ensemble_summary.csv"
    region_out = RESULTS_DIR / "cross_taxon_region_stability.csv"
    scenario_out = RESULTS_DIR / "cross_taxon_scenario_summary.csv"
    taxon_summary.to_csv(taxon_out, index=False)
    region_summary.to_csv(region_out, index=False)
    scenario_summary.to_csv(scenario_out, index=False)

    report = REPORT_DIR / "cross_taxon_ensemble_summary.md"
    lines = [
        "# Cross-Taxon 5-GCM Ensemble Summary",
        "",
        "## Taxon Summary",
        "",
        "```csv",
        taxon_summary.to_csv(index=False).strip(),
        "```",
        "",
        "## Stable Regions",
        "",
        "```csv",
        region_summary.sort_values(["taxon_label", "scenarios_present", "unique_candidate_cells"], ascending=[True, False, False])
        .groupby("taxon_label")
        .head(12)
        .to_csv(index=False)
        .strip(),
        "```",
        "",
        "## Outputs",
        "",
        f"- `{taxon_out}`",
        f"- `{region_out}`",
        f"- `{scenario_out}`",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
