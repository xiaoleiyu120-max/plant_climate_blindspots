"""Cloud rerun: aggregate Tracheophyta GBIF records to a 0.5-degree grid.

This script streams the formal GBIF Tracheophyta SIMPLE_CSV zip, applies the
same occurrence QC and rounded-coordinate filter used by the one-degree cloud
rerun, and exports rounded-filtered 0.5-degree grid metrics.
"""

from __future__ import annotations

import argparse
import csv
import time
import zipfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


DEFAULTS = {
    "latitude_min": -60,
    "latitude_max": 85,
    "coordinate_uncertainty_max_m": 50000,
    "excluded_basis_of_record": ["LIVING_SPECIMEN", "FOSSIL_SPECIMEN"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True, help="GBIF Tracheophyta download zip.")
    parser.add_argument("--out-dir", required=True, help="Output directory for 0.5-degree grid metrics.")
    parser.add_argument("--db", default=None, help="DuckDB database path. Defaults to out-dir/vascular_coord_filter_halfdeg.duckdb.")
    parser.add_argument("--tmp-dir", default=None, help="DuckDB temp directory on fast SSD.")
    parser.add_argument("--threads", default=128, type=int)
    parser.add_argument("--memory-limit", default="180GB")
    parser.add_argument("--chunksize", default=1_000_000, type=int)
    parser.add_argument("--species-threshold", default=50, type=int)
    parser.add_argument("--grid-size", default=0.5, type=float)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-chunks", default=None, type=int, help="Smoke-test limit.")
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


def format_cell_id(lon: pd.Series, lat: pd.Series) -> pd.Series:
    return lon.map(lambda value: f"{value:.1f}") + "_" + lat.map(lambda value: f"{value:.1f}")


def filter_chunk(chunk: pd.DataFrame, grid_size: float) -> pd.DataFrame:
    chunk = chunk.rename(columns={column: column.strip() for column in chunk.columns})
    required = [
        "decimalLatitude",
        "decimalLongitude",
        "speciesKey",
        "datasetKey",
        "basisOfRecord",
        "coordinateUncertaintyInMeters",
    ]
    for column in required:
        if column not in chunk.columns:
            chunk[column] = pd.NA
    chunk["decimalLatitude"] = pd.to_numeric(chunk["decimalLatitude"], errors="coerce")
    chunk["decimalLongitude"] = pd.to_numeric(chunk["decimalLongitude"], errors="coerce")
    chunk["speciesKey"] = pd.to_numeric(chunk["speciesKey"], errors="coerce")
    chunk["coordinateUncertaintyInMeters"] = pd.to_numeric(
        chunk["coordinateUncertaintyInMeters"], errors="coerce"
    )

    mask = (
        chunk["decimalLatitude"].between(DEFAULTS["latitude_min"], DEFAULTS["latitude_max"], inclusive="both")
        & chunk["decimalLongitude"].between(-180, 180, inclusive="both")
        & chunk["speciesKey"].notna()
    )
    uncertainty = chunk["coordinateUncertaintyInMeters"]
    mask &= uncertainty.isna() | (uncertainty <= DEFAULTS["coordinate_uncertainty_max_m"])
    mask &= ~chunk["basisOfRecord"].isin(DEFAULTS["excluded_basis_of_record"])

    kept = chunk.loc[mask, ["decimalLatitude", "decimalLongitude", "speciesKey", "datasetKey"]].copy()
    if kept.empty:
        return kept
    kept["lon_bin"] = (np.floor(kept["decimalLongitude"] / grid_size) * grid_size).round(6)
    kept["lat_bin"] = (np.floor(kept["decimalLatitude"] / grid_size) * grid_size).round(6)
    kept["speciesKey"] = kept["speciesKey"].astype("int64")
    kept["datasetKey"] = kept["datasetKey"].astype("string").fillna("")
    kept["rounded_coord_4dp_key"] = (
        kept["decimalLongitude"].round(4).astype(str)
        + "_"
        + kept["decimalLatitude"].round(4).astype(str)
    )
    return kept[["lon_bin", "lat_bin", "speciesKey", "datasetKey", "rounded_coord_4dp_key"]]


def format_seconds(seconds: float) -> str:
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {sec}s"
    if minutes:
        return f"{minutes}m {sec}s"
    return f"{sec}s"


def main() -> None:
    args = parse_args()
    zip_path = Path(args.zip)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = Path(args.db) if args.db else out_dir / "vascular_coord_filter_halfdeg.duckdb"
    if args.overwrite and db_path.exists():
        db_path.unlink()
    if db_path.exists() and not args.overwrite:
        raise FileExistsError(f"{db_path} exists. Use --overwrite to rebuild.")

    con = duckdb.connect(str(db_path))
    con.execute(f"PRAGMA threads={args.threads}")
    if args.memory_limit != "0":
        con.execute(f"PRAGMA memory_limit='{args.memory_limit}'")
    if args.tmp_dir:
        Path(args.tmp_dir).mkdir(parents=True, exist_ok=True)
        con.execute(f"PRAGMA temp_directory='{args.tmp_dir}'")

    con.execute(
        """
        CREATE TABLE obs (
            lon_bin DOUBLE,
            lat_bin DOUBLE,
            speciesKey BIGINT,
            datasetKey VARCHAR,
            rounded_coord_4dp_key VARCHAR
        )
        """
    )

    member = pick_occurrence_member(zip_path)
    delimiter = sniff_delimiter(zip_path, member)
    use_columns = {
        "decimalLatitude",
        "decimalLongitude",
        "speciesKey",
        "datasetKey",
        "basisOfRecord",
        "coordinateUncertaintyInMeters",
    }

    total_read = 0
    total_kept = 0
    chunks = 0
    started = time.time()
    last_log = started

    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(member) as handle:
            for chunk in pd.read_csv(
                handle,
                sep=delimiter,
                chunksize=args.chunksize,
                low_memory=False,
                dtype=str,
                usecols=lambda column: column.strip() in use_columns,
                on_bad_lines="skip",
            ):
                chunks += 1
                total_read += len(chunk)
                kept = filter_chunk(chunk, args.grid_size)
                total_kept += len(kept)
                if not kept.empty:
                    con.register("chunk_view", kept)
                    con.execute("INSERT INTO obs SELECT * FROM chunk_view")
                    con.unregister("chunk_view")
                now = time.time()
                if now - last_log > 60:
                    print(
                        f"[{format_seconds(now - started)}] chunks={chunks:,} "
                        f"read={total_read:,} kept={total_kept:,}",
                        flush=True,
                    )
                    last_log = now
                if args.max_chunks is not None and chunks >= args.max_chunks:
                    break

    con.execute("CHECKPOINT")
    print("Creating suspicious rounded-coordinate table...", flush=True)
    con.execute(
        f"""
        CREATE TABLE suspicious_rounded_coords AS
        SELECT rounded_coord_4dp_key,
               COUNT(*) AS records,
               COUNT(DISTINCT speciesKey) AS species_observed
        FROM obs
        GROUP BY rounded_coord_4dp_key
        HAVING COUNT(DISTINCT speciesKey) > {args.species_threshold}
        """
    )
    con.execute("CHECKPOINT")

    print("Exporting 0.5-degree adjusted grid metrics...", flush=True)
    adjusted_grid = out_dir / "vascular_plants_gbif_0p5deg_metrics_qc_rounded_filtered.csv"
    con.execute(
        f"""
        COPY (
            WITH filtered AS (
                SELECT o.*
                FROM obs o
                ANTI JOIN suspicious_rounded_coords s
                USING (rounded_coord_4dp_key)
            )
            SELECT
                lon_bin,
                lat_bin,
                COUNT(*) AS records,
                COUNT(DISTINCT speciesKey) AS species_observed,
                COUNT(DISTINCT datasetKey) FILTER (WHERE datasetKey <> '') AS datasets,
                COUNT(*)::DOUBLE / NULLIF(COUNT(DISTINCT speciesKey), 0) AS records_per_species,
                log10(COUNT(*) + 1) AS log10_records,
                log10(COUNT(DISTINCT speciesKey) + 1) AS log10_species,
                log10(COUNT(*) + 1) - log10(COUNT(DISTINCT speciesKey) + 1) AS sampling_intensity_index,
                printf('%.1f_%.1f', lon_bin, lat_bin) AS cell_id,
                floor(lon_bin) AS parent_lon_bin,
                floor(lat_bin) AS parent_lat_bin,
                printf('%.0f_%.0f', floor(lon_bin), floor(lat_bin)) AS parent_1deg_cell_id
            FROM filtered
            GROUP BY lon_bin, lat_bin
            ORDER BY species_observed DESC, records DESC
        ) TO '{adjusted_grid.as_posix()}' (HEADER, DELIMITER ',')
        """
    )

    suspicious_out = out_dir / "vascular_plants_0p5deg_suspicious_rounded_coords.csv"
    con.execute(
        f"""
        COPY (
            SELECT *
            FROM suspicious_rounded_coords
            ORDER BY species_observed DESC, records DESC
        ) TO '{suspicious_out.as_posix()}' (HEADER, DELIMITER ',')
        """
    )

    summary = con.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM obs) AS qc_records_before_filter,
            (SELECT COUNT(*) FROM suspicious_rounded_coords) AS suspicious_rounded_coords,
            (SELECT SUM(records) FROM suspicious_rounded_coords) AS records_in_suspicious_coords,
            (SELECT COUNT(*) FROM obs o ANTI JOIN suspicious_rounded_coords s USING (rounded_coord_4dp_key)) AS qc_records_after_filter,
            (SELECT COUNT(DISTINCT printf('%.1f_%.1f', lon_bin, lat_bin)) FROM obs) AS occupied_halfdeg_cells_before_filter,
            (SELECT COUNT(DISTINCT printf('%.1f_%.1f', lon_bin, lat_bin))
             FROM obs o ANTI JOIN suspicious_rounded_coords s USING (rounded_coord_4dp_key)) AS occupied_halfdeg_cells_after_filter,
            (SELECT COUNT(DISTINCT printf('%.0f_%.0f', floor(lon_bin), floor(lat_bin)))
             FROM obs o ANTI JOIN suspicious_rounded_coords s USING (rounded_coord_4dp_key)) AS occupied_parent_1deg_cells_after_filter
        """
    ).fetchdf()
    summary["read_records"] = total_read
    summary["kept_records_streamed"] = total_kept
    summary["chunks_processed"] = chunks
    summary["grid_size_degrees"] = args.grid_size
    summary["runtime_seconds"] = round(time.time() - started, 2)
    summary_out = out_dir / "vascular_plants_0p5deg_rounded_filter_summary.csv"
    summary.to_csv(summary_out, index=False)

    report = out_dir / "vascular_plants_0p5deg_rounded_filter_report.md"
    lines = [
        "# Vascular Plants 0.5-Degree Rounded-Coordinate Filter Rerun",
        "",
        f"Input zip: `{zip_path}`",
        f"Occurrence member: `{member}`",
        f"Grid size: {args.grid_size} degrees",
        f"Species threshold per rounded coordinate: > {args.species_threshold}",
        f"Chunks processed: {chunks:,}",
        f"Runtime: {format_seconds(time.time() - started)}",
        "",
        "## Summary",
        "",
        "```csv",
        summary.to_csv(index=False).strip(),
        "```",
        "",
        "## Outputs",
        "",
        f"- `{adjusted_grid}`",
        f"- `{suspicious_out}`",
        f"- `{summary_out}`",
        f"- `{db_path}`",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
