"""Combine taxon grid metrics, WDPA coverage and climate exposure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"
REPORT_DIR = PROJECT_ROOT / "reports"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taxon-label", default="orchidaceae")
    parser.add_argument("--taxon-grid", default=None, help="CSV with lon_bin, lat_bin, species_observed and sampling_intensity_index.")
    parser.add_argument("--climate", default=None, help="CSV with lon_bin, lat_bin and climate_exposure.")
    parser.add_argument("--out-dir", default=None)
    return parser.parse_args()


def percentile(series: pd.Series) -> pd.Series:
    return series.rank(method="average", pct=True)


def main() -> None:
    args = parse_args()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    defaults = config["analysis_defaults"]
    assets = config["reuse_assets"]
    local_data_dir = Path(config["local_data_dir"])
    out_dir = Path(args.out_dir) if args.out_dir else local_data_dir / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    taxon_grid = Path(args.taxon_grid) if args.taxon_grid else Path(assets["orchidaceae_qc_grid_metrics"])
    climate_path = Path(args.climate) if args.climate else local_data_dir / "processed" / "climate_exposure_1deg.csv"
    wdpa_path = Path(assets["wdpa_1deg_coverage"])

    if not climate_path.exists():
        raise FileNotFoundError(
            f"Climate exposure table not found: {climate_path}. "
            "Run build_climate_exposure_grid.py or provide --climate."
        )

    taxon = pd.read_csv(taxon_grid)
    climate = pd.read_csv(climate_path)
    wdpa = pd.read_csv(wdpa_path)

    keep_taxon = [
        "lon_bin",
        "lat_bin",
        "records",
        "species_observed",
        "datasets",
        "records_per_species",
        "sampling_intensity_index",
    ]
    taxon = taxon[[column for column in keep_taxon if column in taxon.columns]].copy()
    data = taxon.merge(wdpa, on=["lon_bin", "lat_bin"], how="left")
    data = data.merge(climate[["lon_bin", "lat_bin", "climate_exposure"]], on=["lon_bin", "lat_bin"], how="left")
    data["protected_fraction"] = data["protected_fraction"].fillna(0)

    data["species_percentile"] = percentile(data["species_observed"])
    data["sampling_intensity_percentile"] = percentile(data["sampling_intensity_index"])
    data["protection_percentile"] = percentile(data["protected_fraction"])
    data["climate_exposure_percentile"] = percentile(data["climate_exposure"])

    data["candidate_climate_blindspot"] = (
        (data["species_percentile"] >= defaults["richness_percentile_min"])
        & (data["sampling_intensity_percentile"] <= defaults["sampling_percentile_max"])
        & (data["protected_fraction"] < defaults["protected_fraction_max"])
        & (data["climate_exposure_percentile"] >= defaults["climate_exposure_percentile_min"])
    )
    data["climate_blindspot_score"] = (
        data["species_percentile"]
        + (1 - data["sampling_intensity_percentile"])
        + (1 - data["protected_fraction"].clip(0, 1))
        + data["climate_exposure_percentile"].fillna(0)
    )

    metrics_out = out_dir / f"{args.taxon_label}_climate_blindspot_metrics.csv"
    candidates_out = out_dir / f"{args.taxon_label}_candidate_climate_blindspots.csv"
    data.sort_values("climate_blindspot_score", ascending=False).to_csv(metrics_out, index=False)
    candidates = data[data["candidate_climate_blindspot"]].sort_values("climate_blindspot_score", ascending=False)
    candidates.to_csv(candidates_out, index=False)

    report = REPORT_DIR / f"{args.taxon_label}_climate_blindspot_report.md"
    lines = [
        f"# {args.taxon_label} Climate-Change Blindspot Report",
        "",
        f"Taxon grid: `{taxon_grid}`",
        f"WDPA grid: `{wdpa_path}`",
        f"Climate exposure: `{climate_path}`",
        "",
        "## Candidate Rule",
        "",
        f"- documented richness percentile >= {defaults['richness_percentile_min']}",
        f"- sampling-intensity percentile <= {defaults['sampling_percentile_max']}",
        f"- protected fraction < {defaults['protected_fraction_max']}",
        f"- climate-exposure percentile >= {defaults['climate_exposure_percentile_min']}",
        "",
        f"Candidate cells: {len(candidates):,}",
        "",
        "## Outputs",
        "",
        f"- `{metrics_out}`",
        f"- `{candidates_out}`",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
