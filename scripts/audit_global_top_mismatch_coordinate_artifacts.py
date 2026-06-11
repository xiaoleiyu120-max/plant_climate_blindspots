"""Audit rounded-coordinate artefacts in global top-mismatch cells.

The full vascular-plant GBIF download was streamed directly to grid metrics, so
the family-scale rounded-coordinate cluster filter was not applied globally.
This audit scans the original Tracheophyta download and evaluates only cells
that entered the global top-5% mismatch union, which directly tests the main
result's exposure to coordinate-cluster artefacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORT_DIR = PROJECT_ROOT / "reports"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", default=None, help="GBIF Tracheophyta download zip.")
    parser.add_argument("--target-cells", default=None, help="CSV containing global top-mismatch cells.")
    parser.add_argument("--chunksize", default=500_000, type=int)
    parser.add_argument("--species-threshold", default=50, type=int)
    parser.add_argument("--max-chunks", default=None, type=int, help="Optional smoke-test limit.")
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
    return {column: column.strip() for column in columns}


def filter_chunk(chunk: pd.DataFrame, config: dict) -> pd.DataFrame:
    defaults = config["analysis_defaults"]
    chunk = chunk.rename(columns=normalize_columns(list(chunk.columns)))
    required = [
        "decimalLatitude",
        "decimalLongitude",
        "speciesKey",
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
        chunk["decimalLatitude"].between(defaults["latitude_min"], defaults["latitude_max"], inclusive="both")
        & chunk["decimalLongitude"].between(-180, 180, inclusive="both")
        & chunk["speciesKey"].notna()
    )
    uncertainty = chunk["coordinateUncertaintyInMeters"]
    mask &= uncertainty.isna() | (uncertainty <= defaults["coordinate_uncertainty_max_m"])
    mask &= ~chunk["basisOfRecord"].isin(defaults["excluded_basis_of_record"])
    return chunk.loc[mask, ["decimalLatitude", "decimalLongitude", "speciesKey"]].copy()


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
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data_root = Path(config["local_data_dir"])
    zip_path = Path(args.zip) if args.zip else data_root / "raw/gbif/vascular_plants/gbif_vascular_plants.zip"
    target_path = Path(args.target_cells) if args.target_cells else RESULTS_DIR / "global_mismatch_ecoregion_overlay_cells.csv"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    targets = pd.read_csv(target_path)
    targets["lon_bin_int"] = pd.to_numeric(targets["lon_bin"], errors="coerce").astype("Int64")
    targets["lat_bin_int"] = pd.to_numeric(targets["lat_bin"], errors="coerce").astype("Int64")
    target_pairs = set(zip(targets["lon_bin_int"].astype(int), targets["lat_bin_int"].astype(int)))
    target_meta = targets.drop_duplicates("cell_id").set_index("cell_id")

    member = pick_occurrence_member(zip_path)
    delimiter = sniff_delimiter(zip_path, member)

    cluster_records: defaultdict[tuple[str, str], int] = defaultdict(int)
    cluster_species: defaultdict[tuple[str, str], set[int]] = defaultdict(set)
    cell_records: defaultdict[str, int] = defaultdict(int)
    cell_species: defaultdict[str, set[int]] = defaultdict(set)

    total_read = 0
    total_qc = 0
    total_target_records = 0
    chunks_processed = 0
    started = time.time()

    use_columns = {
        "decimalLatitude",
        "decimalLongitude",
        "speciesKey",
        "basisOfRecord",
        "coordinateUncertaintyInMeters",
    }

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
                chunks_processed += 1
                total_read += len(chunk)
                kept = filter_chunk(chunk, config)
                total_qc += len(kept)
                if not kept.empty:
                    kept["lon_bin"] = kept["decimalLongitude"].apply(math.floor).astype("int16")
                    kept["lat_bin"] = kept["decimalLatitude"].apply(math.floor).astype("int16")
                    mask = [
                        (int(lon_bin), int(lat_bin)) in target_pairs
                        for lon_bin, lat_bin in zip(kept["lon_bin"], kept["lat_bin"])
                    ]
                    target = kept.loc[mask].copy()
                    if not target.empty:
                        target["cell_id"] = (
                            target["lon_bin"].astype(int).astype(str)
                            + "_"
                            + target["lat_bin"].astype(int).astype(str)
                        )
                        target["rounded_coord_4dp_key"] = (
                            target["decimalLongitude"].round(4).astype(str)
                            + "_"
                            + target["decimalLatitude"].round(4).astype(str)
                        )
                        total_target_records += len(target)
                        counts = target.groupby(["cell_id", "rounded_coord_4dp_key"], dropna=False).size()
                        for (cell_id, rounded_key), records in counts.items():
                            cluster_records[(str(cell_id), str(rounded_key))] += int(records)

                        species_pairs = target[
                            ["cell_id", "rounded_coord_4dp_key", "speciesKey"]
                        ].drop_duplicates()
                        species_pairs["speciesKey"] = species_pairs["speciesKey"].astype("int64")
                        for (cell_id, rounded_key), group in species_pairs.groupby(
                            ["cell_id", "rounded_coord_4dp_key"], dropna=False
                        ):
                            species_set = set(group["speciesKey"].tolist())
                            cluster_species[(str(cell_id), str(rounded_key))].update(species_set)
                            cell_species[str(cell_id)].update(species_set)

                        cell_counts = target.groupby("cell_id", dropna=False).size()
                        for cell_id, records in cell_counts.items():
                            cell_records[str(cell_id)] += int(records)

                if args.max_chunks is not None and chunks_processed >= args.max_chunks:
                    break

    cluster_rows = []
    for key, records in cluster_records.items():
        cell_id, rounded_key = key
        species_count = len(cluster_species[key])
        cluster_rows.append(
            {
                "cell_id": cell_id,
                "rounded_coord_4dp_key": rounded_key,
                "records": records,
                "species_observed": species_count,
                "suspicious_cluster": species_count > args.species_threshold,
            }
        )
    clusters = pd.DataFrame(cluster_rows)
    if clusters.empty:
        clusters = pd.DataFrame(
            columns=["cell_id", "rounded_coord_4dp_key", "records", "species_observed", "suspicious_cluster"]
        )

    cell_rows = []
    suspicious_by_cell: dict[str, set[int]] = defaultdict(set)
    suspicious_records_by_cell: defaultdict[str, int] = defaultdict(int)
    suspicious_clusters = clusters[clusters["suspicious_cluster"]].copy()
    for _, row in suspicious_clusters.iterrows():
        key = (str(row["cell_id"]), str(row["rounded_coord_4dp_key"]))
        suspicious_by_cell[str(row["cell_id"])].update(cluster_species[key])
        suspicious_records_by_cell[str(row["cell_id"])] += int(row["records"])

    for cell_id in sorted(target_meta.index.astype(str)):
        records = cell_records.get(cell_id, 0)
        species = len(cell_species.get(cell_id, set()))
        suspicious_records = suspicious_records_by_cell.get(cell_id, 0)
        suspicious_species = len(suspicious_by_cell.get(cell_id, set()))
        cell_rows.append(
            {
                "cell_id": cell_id,
                "records_in_audit": records,
                "species_observed_in_audit": species,
                "suspicious_clusters": int((suspicious_clusters["cell_id"].astype(str) == cell_id).sum()),
                "suspicious_records": suspicious_records,
                "suspicious_species_observed": suspicious_species,
                "suspicious_record_fraction": suspicious_records / records if records else 0,
                "suspicious_species_fraction": suspicious_species / species if species else 0,
            }
        )
    cell_audit = pd.DataFrame(cell_rows)
    meta_cols = [
        "cell_id",
        "lon_bin",
        "lat_bin",
        "region",
        "ECO_NAME",
        "BIOME_NAME",
        "REALM",
        "median_mismatch_score",
        "scenarios_top_1pct",
        "scenarios_top_5pct",
    ]
    meta = targets[[column for column in meta_cols if column in targets.columns]].drop_duplicates("cell_id")
    cell_audit = meta.merge(cell_audit, on="cell_id", how="right")
    cell_audit = cell_audit.sort_values(
        ["suspicious_species_fraction", "suspicious_record_fraction", "median_mismatch_score"],
        ascending=False,
    )

    suspicious_out = RESULTS_DIR / "global_top5_coordinate_artifact_suspicious_clusters.csv"
    top_clusters_out = RESULTS_DIR / "global_top5_coordinate_artifact_top_clusters.csv"
    cell_out = RESULTS_DIR / "global_top5_coordinate_artifact_cell_audit.csv"
    top_cells_out = RESULTS_DIR / "global_top5_coordinate_artifact_highest_cells.csv"
    report_out = REPORT_DIR / "global_top5_coordinate_artifact_audit_report.md"

    suspicious_clusters.sort_values(["species_observed", "records"], ascending=False).to_csv(
        suspicious_out, index=False
    )
    clusters.sort_values(["species_observed", "records"], ascending=False).head(5000).to_csv(top_clusters_out, index=False)
    cell_audit.to_csv(cell_out, index=False)
    cell_audit.head(100).to_csv(top_cells_out, index=False)

    suspicious_cell_count = int((cell_audit["suspicious_clusters"] > 0).sum())
    high_species_fraction_count = int((cell_audit["suspicious_species_fraction"] >= 0.10).sum())
    high_record_fraction_count = int((cell_audit["suspicious_record_fraction"] >= 0.10).sum())
    elapsed = time.time() - started

    lines = [
        "# Global Top-5% Mismatch Coordinate-Artefact Audit",
        "",
        "This audit scans the original Tracheophyta GBIF download but retains only records falling inside cells that entered the global top-5% mismatch class in at least one SSP/period combination.",
        "",
        "## Audit Settings",
        "",
        f"- Input zip: `{zip_path}`",
        f"- Occurrence member: `{member}`",
        f"- Target cells: `{target_path}`",
        f"- Target cell count: {len(target_pairs):,}",
        f"- Rounded-coordinate key: decimal longitude and latitude rounded to four decimals",
        f"- Suspicious cluster threshold: > {args.species_threshold} documented species at the same rounded coordinate",
        f"- Chunks processed: {chunks_processed:,}",
        f"- Full run: {args.max_chunks is None}",
        f"- Runtime: {format_seconds(elapsed)}",
        "",
        "## Record Counts",
        "",
        f"- Records read: {total_read:,}",
        f"- QC-passed records: {total_qc:,}",
        f"- QC-passed records in target cells: {total_target_records:,}",
        f"- Rounded-coordinate clusters in target cells: {len(clusters):,}",
        f"- Suspicious rounded-coordinate clusters: {len(suspicious_clusters):,}",
        f"- Target cells with at least one suspicious cluster: {suspicious_cell_count:,}",
        f"- Target cells with suspicious species fraction >= 10%: {high_species_fraction_count:,}",
        f"- Target cells with suspicious record fraction >= 10%: {high_record_fraction_count:,}",
        "",
        "## Highest Cell-Level Suspicious Fractions",
        "",
        "```csv",
        cell_audit.head(25).to_csv(index=False).strip(),
        "```",
        "",
        "## Largest Suspicious Clusters",
        "",
        "```csv",
        suspicious_clusters.sort_values(["species_observed", "records"], ascending=False)
        .head(25)
        .to_csv(index=False)
        .strip(),
        "```",
        "",
        "## Outputs",
        "",
        f"- `{cell_out}`",
        f"- `{suspicious_out}`",
        f"- `{top_clusters_out}`",
        f"- `{top_cells_out}`",
        f"- `{supp_out}`",
    ]
    report_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report_out)


if __name__ == "__main__":
    main()
