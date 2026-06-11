"""Stream a large GBIF zip directly to 1-degree grid metrics.

This is intended for very large downloads such as global vascular plants, where
writing a full occurrence-detail Parquet is unnecessary. It aggregates record,
species and dataset counts by 1-degree cell in chunks.
"""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"
REPORT_DIR = PROJECT_ROOT / "reports"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taxon-label", required=True)
    parser.add_argument("--zip", required=True, help="GBIF download zip.")
    parser.add_argument("--out", default=None, help="Output grid metrics CSV.")
    parser.add_argument("--chunksize", default=500_000, type=int)
    parser.add_argument("--max-species-per-rounded-coord", default=50, type=int)
    parser.add_argument(
        "--skip-rounded-coord-screen",
        action="store_true",
        help="Skip coordinate-cluster filtering for very large downloads; still report that it was skipped.",
    )
    return parser.parse_args()


def pick_occurrence_member(zip_path: Path) -> str:
    with zipfile.ZipFile(zip_path) as archive:
        candidates = [
            info
            for info in archive.infolist()
            if not info.is_dir()
            and Path(info.filename).name.lower() in {"occurrence.txt", "occurrence.csv", "verbatim.txt"}
        ]
        if not candidates:
            candidates = [
                info
                for info in archive.infolist()
                if not info.is_dir() and Path(info.filename).suffix.lower() in {".txt", ".csv", ".tsv"}
            ]
        if not candidates:
            raise FileNotFoundError(f"No occurrence-like text file found inside {zip_path}")
        return max(candidates, key=lambda info: info.file_size).filename


def sniff_delimiter(zip_path: Path, member: str) -> str:
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(member) as handle:
            sample = handle.read(8192).decode("utf-8", errors="replace")
    try:
        return csv.Sniffer().sniff(sample, delimiters="\t,;").delimiter
    except csv.Error:
        return "\t"


def normalize_columns(columns: list[str]) -> dict[str, str]:
    return {column: ("orderName" if column.strip() == "order" else column.strip()) for column in columns}


def filter_chunk(chunk: pd.DataFrame, config: dict) -> pd.DataFrame:
    defaults = config["analysis_defaults"]
    chunk = chunk.rename(columns=normalize_columns(list(chunk.columns)))
    required = ["decimalLatitude", "decimalLongitude", "speciesKey", "datasetKey", "basisOfRecord"]
    for column in required:
        if column not in chunk.columns:
            chunk[column] = pd.NA
    chunk["decimalLatitude"] = pd.to_numeric(chunk["decimalLatitude"], errors="coerce")
    chunk["decimalLongitude"] = pd.to_numeric(chunk["decimalLongitude"], errors="coerce")
    chunk["speciesKey"] = pd.to_numeric(chunk["speciesKey"], errors="coerce")
    if "coordinateUncertaintyInMeters" in chunk.columns:
        chunk["coordinateUncertaintyInMeters"] = pd.to_numeric(
            chunk["coordinateUncertaintyInMeters"], errors="coerce"
        )
    else:
        chunk["coordinateUncertaintyInMeters"] = pd.NA
    mask = (
        chunk["decimalLatitude"].between(defaults["latitude_min"], defaults["latitude_max"], inclusive="both")
        & chunk["decimalLongitude"].between(-180, 180, inclusive="both")
        & chunk["speciesKey"].notna()
    )
    uncertainty = chunk["coordinateUncertaintyInMeters"]
    mask &= uncertainty.isna() | (uncertainty <= defaults["coordinate_uncertainty_max_m"])
    mask &= ~chunk["basisOfRecord"].isin(defaults["excluded_basis_of_record"])
    return chunk.loc[
        mask,
        ["decimalLatitude", "decimalLongitude", "speciesKey", "datasetKey"],
    ].copy()


def main() -> None:
    args = parse_args()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data_root = Path(config["local_data_dir"])
    zip_path = Path(args.zip)
    out_path = Path(args.out) if args.out else data_root / "processed" / f"{args.taxon_label}_gbif_1deg_metrics_qc.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    member = pick_occurrence_member(zip_path)
    delimiter = sniff_delimiter(zip_path, member)

    cell_records: defaultdict[tuple[int, int], int] = defaultdict(int)
    cell_species: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
    cell_datasets: defaultdict[tuple[int, int], set[str]] = defaultdict(set)

    total_read = 0
    total_kept_before_coord_filter = 0

    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(member) as handle:
            for chunk in pd.read_csv(
                handle,
                sep=delimiter,
                chunksize=args.chunksize,
                low_memory=False,
                dtype=str,
                on_bad_lines="skip",
            ):
                total_read += len(chunk)
                kept = filter_chunk(chunk, config)
                total_kept_before_coord_filter += len(kept)
                if kept.empty:
                    continue
                kept["lon_bin"] = np.floor(kept["decimalLongitude"]).astype("int16")
                kept["lat_bin"] = np.floor(kept["decimalLatitude"]).astype("int16")
                counts = kept.groupby(["lon_bin", "lat_bin"], dropna=False).size()
                for (lon_bin, lat_bin), records in counts.items():
                    cell_records[(int(lon_bin), int(lat_bin))] += int(records)

                species_pairs = kept[["lon_bin", "lat_bin", "speciesKey"]].drop_duplicates()
                for (lon_bin, lat_bin), group in species_pairs.groupby(["lon_bin", "lat_bin"], dropna=False):
                    cell_species[(int(lon_bin), int(lat_bin))].update(group["speciesKey"].astype("int64").tolist())

                dataset_rows = kept[kept["datasetKey"].notna()][["lon_bin", "lat_bin", "datasetKey"]].drop_duplicates()
                for (lon_bin, lat_bin), group in dataset_rows.groupby(["lon_bin", "lat_bin"], dropna=False):
                    cell_datasets[(int(lon_bin), int(lat_bin))].update(group["datasetKey"].astype(str).tolist())

    rows = []
    for lon_bin, lat_bin in sorted(cell_records):
        records = cell_records[(lon_bin, lat_bin)]
        species_observed = len(cell_species[(lon_bin, lat_bin)])
        datasets = len(cell_datasets[(lon_bin, lat_bin)])
        rows.append(
            {
                "lon_bin": lon_bin,
                "lat_bin": lat_bin,
                "records": records,
                "species_observed": species_observed,
                "datasets": datasets,
            }
        )
    grid = pd.DataFrame(rows)
    grid["records_per_species"] = grid["records"] / grid["species_observed"].replace(0, np.nan)
    grid["log10_records"] = np.log10(grid["records"] + 1)
    grid["log10_species"] = np.log10(grid["species_observed"] + 1)
    grid["sampling_intensity_index"] = grid["log10_records"] - grid["log10_species"]
    grid["cell_id"] = grid["lon_bin"].astype(int).astype(str) + "_" + grid["lat_bin"].astype(int).astype(str)
    grid = grid.sort_values(["species_observed", "records"], ascending=False)

    grid.to_csv(out_path, index=False)

    report = REPORT_DIR / f"{args.taxon_label}_stream_grid_metrics_report.md"
    lines = [
        f"# Streamed GBIF Grid Metrics: {args.taxon_label}",
        "",
        f"Input zip: `{zip_path}`",
        f"Occurrence member: `{member}`",
        f"Delimiter: `{repr(delimiter)}`",
        f"Output grid metrics: `{out_path}`",
        "",
        f"Read records: {total_read:,}",
        f"QC-passed records before rounded-coordinate screen: {total_kept_before_coord_filter:,}",
        "Rounded-coordinate screen: skipped for large global streaming aggregation",
        f"Final grid records: {int(grid['records'].sum()):,}",
        f"Occupied 1-degree cells: {len(grid):,}",
        f"Grid-level species-observed sum: {int(grid['species_observed'].sum()):,}",
        f"Maximum documented species in a cell: {int(grid['species_observed'].max()) if len(grid) else 0:,}",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
