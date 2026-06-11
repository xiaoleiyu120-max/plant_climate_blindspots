"""Convert a GBIF SIMPLE_CSV or Darwin Core Archive zip to filtered Parquet.

The converter keeps the columns needed for grid aggregation and applies the
same first-pass occurrence filters used by the blindspot workflow.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"
REPORT_DIR = PROJECT_ROOT / "reports"

DEFAULT_COLUMNS = [
    "gbifID",
    "datasetKey",
    "kingdom",
    "phylum",
    "class",
    "order",
    "orderName",
    "family",
    "genus",
    "species",
    "taxonRank",
    "scientificName",
    "countryCode",
    "decimalLatitude",
    "decimalLongitude",
    "coordinateUncertaintyInMeters",
    "eventDate",
    "year",
    "taxonKey",
    "speciesKey",
    "basisOfRecord",
    "institutionCode",
    "collectionCode",
    "license",
    "publishingOrgKey",
    "lastInterpreted",
    "issue",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taxon-label", required=True)
    parser.add_argument("--zip", required=True, help="GBIF download zip.")
    parser.add_argument("--out", default=None, help="Output Parquet path.")
    parser.add_argument("--chunksize", default=250_000, type=int)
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
    mapping = {}
    for column in columns:
        canonical = column.strip()
        if canonical == "order":
            mapping[column] = "orderName"
        else:
            mapping[column] = canonical
    return mapping


def filter_chunk(chunk: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, dict[str, int]]:
    defaults = config["analysis_defaults"]
    before = len(chunk)
    chunk = chunk.rename(columns=normalize_columns(list(chunk.columns)))

    required = ["decimalLatitude", "decimalLongitude", "speciesKey"]
    for column in required:
        if column not in chunk.columns:
            chunk[column] = pd.NA

    chunk["decimalLatitude"] = pd.to_numeric(chunk["decimalLatitude"], errors="coerce")
    chunk["decimalLongitude"] = pd.to_numeric(chunk["decimalLongitude"], errors="coerce")
    chunk["speciesKey"] = pd.to_numeric(chunk["speciesKey"], errors="coerce")
    if "year" in chunk.columns:
        chunk["year"] = pd.to_numeric(chunk["year"], errors="coerce")
    if "coordinateUncertaintyInMeters" in chunk.columns:
        chunk["coordinateUncertaintyInMeters"] = pd.to_numeric(
            chunk["coordinateUncertaintyInMeters"], errors="coerce"
        )
    else:
        chunk["coordinateUncertaintyInMeters"] = pd.NA
    if "basisOfRecord" not in chunk.columns:
        chunk["basisOfRecord"] = pd.NA

    mask = (
        chunk["decimalLatitude"].between(defaults["latitude_min"], defaults["latitude_max"], inclusive="both")
        & chunk["decimalLongitude"].between(-180, 180, inclusive="both")
        & chunk["speciesKey"].notna()
    )
    uncertainty = chunk["coordinateUncertaintyInMeters"]
    mask &= uncertainty.isna() | (uncertainty <= defaults["coordinate_uncertainty_max_m"])
    mask &= ~chunk["basisOfRecord"].isin(defaults["excluded_basis_of_record"])

    kept = chunk.loc[mask, [column for column in DEFAULT_COLUMNS if column in chunk.columns]].copy()
    if "orderName" not in kept.columns and "order" in chunk.columns:
        kept["orderName"] = chunk.loc[mask, "order"]

    stats = {
        "read_records": before,
        "kept_records": len(kept),
        "dropped_records": before - len(kept),
    }
    return kept, stats


def main() -> None:
    args = parse_args()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data_root = Path(config["local_data_dir"])
    zip_path = Path(args.zip)
    out_path = Path(args.out) if args.out else data_root / "parquet" / f"gbif_{args.taxon_label}_clean_georef.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    member = pick_occurrence_member(zip_path)
    delimiter = sniff_delimiter(zip_path, member)
    if out_path.exists():
        out_path.unlink()
    writer: pq.ParquetWriter | None = None
    total_read = 0
    total_kept = 0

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
                kept, stats = filter_chunk(chunk, config)
                total_read += stats["read_records"]
                total_kept += stats["kept_records"]
                if len(kept):
                    kept["lon_bin"] = kept["decimalLongitude"].apply(math.floor).astype("int16")
                    kept["lat_bin"] = kept["decimalLatitude"].apply(math.floor).astype("int16")
                    kept["cell_id"] = kept["lon_bin"].astype(str) + "_" + kept["lat_bin"].astype(str)
                    table = pa.Table.from_pandas(kept, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(out_path, table.schema, compression="snappy")
                    writer.write_table(table)

    if writer is not None:
        writer.close()
    else:
        pd.DataFrame().to_parquet(out_path, index=False)

    report = REPORT_DIR / f"{args.taxon_label}_gbif_zip_to_parquet_report.md"
    lines = [
        f"# GBIF Zip To Parquet: {args.taxon_label}",
        "",
        f"Input zip: `{zip_path}`",
        f"Occurrence member: `{member}`",
        f"Delimiter: `{repr(delimiter)}`",
        f"Output Parquet: `{out_path}`",
        "",
        f"Read records: {total_read:,}",
        f"Kept records after first-pass QC: {total_kept:,}",
        f"Dropped records: {total_read - total_kept:,}",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
