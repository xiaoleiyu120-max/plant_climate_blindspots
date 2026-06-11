"""Aggregate a cleaned GBIF Parquet file to 1-degree taxon grid metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"
REPORT_DIR = PROJECT_ROOT / "reports"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taxon-label", required=True)
    parser.add_argument("--parquet", required=True, help="Cleaned occurrence Parquet.")
    parser.add_argument("--out", default=None, help="Output grid metrics CSV.")
    parser.add_argument(
        "--max-species-per-rounded-coord",
        default=50,
        type=int,
        help="Drop exact 4-decimal coordinate clusters with more than this many species. Use 0 to disable.",
    )
    return parser.parse_args()


def ensure_grid_bins(data: pd.DataFrame) -> pd.DataFrame:
    if "lon_bin" not in data.columns:
        data["lon_bin"] = np.floor(pd.to_numeric(data["decimalLongitude"], errors="coerce")).astype("Int16")
    if "lat_bin" not in data.columns:
        data["lat_bin"] = np.floor(pd.to_numeric(data["decimalLatitude"], errors="coerce")).astype("Int16")
    if "cell_id" not in data.columns:
        data["cell_id"] = data["lon_bin"].astype(str) + "_" + data["lat_bin"].astype(str)
    return data


def main() -> None:
    args = parse_args()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data_root = Path(config["local_data_dir"])
    parquet_path = Path(args.parquet)
    out_path = Path(args.out) if args.out else data_root / "processed" / f"{args.taxon_label}_gbif_1deg_metrics_qc.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    columns = [
        "gbifID",
        "datasetKey",
        "countryCode",
        "basisOfRecord",
        "speciesKey",
        "decimalLatitude",
        "decimalLongitude",
        "lon_bin",
        "lat_bin",
        "cell_id",
    ]
    available_columns = set(pq.ParquetFile(parquet_path).schema_arrow.names)
    data = pd.read_parquet(parquet_path, columns=[c for c in columns if c in available_columns])
    data = ensure_grid_bins(data)
    data = data.dropna(subset=["lon_bin", "lat_bin", "speciesKey"]).copy()
    records_before_coordinate_cluster_filter = len(data)

    data["rounded_coord_4dp_key"] = (
        pd.to_numeric(data["decimalLongitude"], errors="coerce").round(4).astype(str)
        + "_"
        + pd.to_numeric(data["decimalLatitude"], errors="coerce").round(4).astype(str)
    )
    coordinate_clusters = data.groupby("rounded_coord_4dp_key")["speciesKey"].nunique()
    if args.max_species_per_rounded_coord > 0:
        suspicious_coords = set(coordinate_clusters[coordinate_clusters > args.max_species_per_rounded_coord].index)
        suspicious_records = int(data["rounded_coord_4dp_key"].isin(suspicious_coords).sum())
        data = data[~data["rounded_coord_4dp_key"].isin(suspicious_coords)].copy()
    else:
        suspicious_coords = set()
        suspicious_records = 0

    grouped = (
        data.groupby(["lon_bin", "lat_bin"], dropna=False)
        .agg(
            records=("gbifID", "count") if "gbifID" in data.columns else ("speciesKey", "count"),
            species_observed=("speciesKey", "nunique"),
            datasets=("datasetKey", "nunique") if "datasetKey" in data.columns else ("speciesKey", "count"),
            countries_in_bin=("countryCode", "nunique") if "countryCode" in data.columns else ("speciesKey", "count"),
            basis_types=("basisOfRecord", "nunique") if "basisOfRecord" in data.columns else ("speciesKey", "count"),
            rounded_coord_4dp=("rounded_coord_4dp_key", "nunique"),
        )
        .reset_index()
    )
    grouped["records_per_species"] = grouped["records"] / grouped["species_observed"].replace(0, np.nan)
    grouped["log10_records"] = np.log10(grouped["records"] + 1)
    grouped["log10_species"] = np.log10(grouped["species_observed"] + 1)
    grouped["sampling_intensity_index"] = grouped["log10_records"] - grouped["log10_species"]
    grouped["cell_id"] = grouped["lon_bin"].astype(int).astype(str) + "_" + grouped["lat_bin"].astype(int).astype(str)
    grouped = grouped.sort_values(["species_observed", "records"], ascending=False)
    grouped.to_csv(out_path, index=False)

    report = REPORT_DIR / f"{args.taxon_label}_grid_metrics_report.md"
    lines = [
        f"# Taxon Grid Metrics: {args.taxon_label}",
        "",
        f"Input Parquet: `{parquet_path}`",
        f"Output grid metrics: `{out_path}`",
        "",
        f"Records before rounded-coordinate cluster filter: {records_before_coordinate_cluster_filter:,}",
        f"QC-passed records after rounded-coordinate cluster filter: {len(data):,}",
        f"Suspicious rounded-coordinate clusters removed: {len(suspicious_coords):,}",
        f"Records removed from suspicious rounded coordinates: {suspicious_records:,}",
        f"Rounded-coordinate species threshold: {args.max_species_per_rounded_coord}",
        f"Occupied 1-degree cells: {len(grouped):,}",
        f"Documented species: {int(data['speciesKey'].nunique()):,}",
        f"Median records per occupied cell: {float(grouped['records'].median()):.2f}",
        f"Median documented species per occupied cell: {float(grouped['species_observed'].median()):.2f}",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
