"""Score 0.5-degree global vascular-plant mismatch sensitivity outputs.

The occurrence layer is reaggregated to 0.5 degrees. By default, climate exposure
and protected-area fraction are joined from their parent 1-degree cell. This
makes the output a resolution sensitivity analysis for occurrence aggregation
and top-cell geography, not a full sub-degree environmental rerun.
"""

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
except Exception:  # pragma: no cover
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
    parser.add_argument("--grid-halfdeg", required=True, help="Rounded-filtered 0.5-degree grid metrics CSV.")
    parser.add_argument("--wdpa", required=True, help="1-degree protected-area coverage CSV.")
    parser.add_argument("--climate-dir", required=True, help="Directory containing 1-degree 5-GCM ensemble climate CSVs.")
    parser.add_argument("--main-1deg-cells", default=None, help="Optional 1-degree primary cell-stability CSV for overlap.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--suffix", default="0p5deg_parent1deg_env")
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
    data = grid.copy()
    data["parent_lon_bin"] = np.floor(data["lon_bin"]).astype(int)
    data["parent_lat_bin"] = np.floor(data["lat_bin"]).astype(int)
    data = data.merge(
        wdpa[["lon_bin", "lat_bin", "protected_fraction"]].rename(
            columns={"lon_bin": "parent_lon_bin", "lat_bin": "parent_lat_bin"}
        ),
        on=["parent_lon_bin", "parent_lat_bin"],
        how="left",
    )
    data = data.merge(
        climate[["lon_bin", "lat_bin", "climate_exposure"]].rename(
            columns={"lon_bin": "parent_lon_bin", "lat_bin": "parent_lat_bin"}
        ),
        on=["parent_lon_bin", "parent_lat_bin"],
        how="left",
    )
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
    data["parent_1deg_cell_id"] = data["parent_lon_bin"].astype(str) + "_" + data["parent_lat_bin"].astype(str)
    return data.sort_values("global_mismatch_score", ascending=False)


def load_main_1deg(path: str | None) -> pd.DataFrame | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    data = pd.read_csv(p)
    if "scenarios_top_5pct" in data.columns:
        data["main_1deg_top5"] = data["scenarios_top_5pct"] > 0
        data["main_1deg_top1"] = data.get("scenarios_top_1pct", 0) > 0
    elif "median_mismatch_score" in data.columns:
        data["main_1deg_top5"] = data["median_mismatch_score"] >= data["median_mismatch_score"].quantile(0.95)
        data["main_1deg_top1"] = data["median_mismatch_score"] >= data["median_mismatch_score"].quantile(0.99)
    else:
        raise ValueError("Main 1-degree cell file must contain scenarios_top_5pct or median_mismatch_score.")
    return data[["cell_id", "region", "main_1deg_top5", "main_1deg_top1"]].copy()


def main() -> None:
    args = parse_args()
    grid_path = Path(args.grid_halfdeg)
    wdpa_path = Path(args.wdpa)
    climate_dir = Path(args.climate_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grid = pd.read_csv(grid_path)
    wdpa = pd.read_csv(wdpa_path)
    main_1deg = load_main_1deg(args.main_1deg_cells)

    all_frames = []
    scenario_rows = []
    columns = [
        "scenario_key",
        "ssp",
        "period",
        "lon_bin",
        "lat_bin",
        "cell_id",
        "parent_lon_bin",
        "parent_lat_bin",
        "parent_1deg_cell_id",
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
                "valid_halfdeg_cells": len(scored),
                "top_1pct_halfdeg_cells": int(scored["top_1pct_mismatch"].sum()),
                "top_5pct_halfdeg_cells": int(scored["top_5pct_mismatch"].sum()),
                "top_5pct_parent_1deg_cells": int(scored.loc[scored["top_5pct_mismatch"], "parent_1deg_cell_id"].nunique()),
                "median_score": float(scored["global_mismatch_score"].median()),
                "max_score": float(scored["global_mismatch_score"].max()),
                "top_region": str(scored.iloc[0]["region"]) if len(scored) else "",
            }
        )

    all_scores = pd.concat(all_frames, ignore_index=True)
    all_out = out_dir / f"vascular_plants_global_mismatch_scores_all_{args.suffix}.csv"
    all_scores.to_csv(all_out, index=False)

    cell_summary = (
        all_scores.groupby(["cell_id", "lon_bin", "lat_bin", "parent_1deg_cell_id", "region"], dropna=False)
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
            top_5pct_halfdeg_cells=("cell_id", "nunique"),
            top_1pct_halfdeg_cells=("scenarios_top_1pct", lambda values: int((values > 0).sum())),
            top_5pct_parent_1deg_cells=("parent_1deg_cell_id", "nunique"),
            median_mismatch_score=("median_mismatch_score", "median"),
            max_mismatch_score=("max_mismatch_score", "max"),
            median_species_observed=("species_observed", "median"),
            median_sampling_gap_percentile=("median_sampling_gap_percentile", "median"),
            median_climate_exposure_percentile=("median_climate_exposure_percentile", "median"),
            median_protected_fraction=("median_protected_fraction", "median"),
        )
        .reset_index()
        .sort_values(["top_1pct_halfdeg_cells", "top_5pct_halfdeg_cells", "max_mismatch_score"], ascending=False)
    )
    region_out = out_dir / f"vascular_plants_global_mismatch_region_summary_{args.suffix}.csv"
    region_summary.to_csv(region_out, index=False)

    scenario_df = pd.DataFrame(scenario_rows)
    scenario_out = out_dir / f"vascular_plants_global_mismatch_scenario_summary_{args.suffix}.csv"
    scenario_df.to_csv(scenario_out, index=False)

    overlap_rows = []
    if main_1deg is not None:
        halfdeg_parents_top5 = set(cell_summary.loc[cell_summary["scenarios_top_5pct"] > 0, "parent_1deg_cell_id"].astype(str))
        halfdeg_parents_top1 = set(cell_summary.loc[cell_summary["scenarios_top_1pct"] > 0, "parent_1deg_cell_id"].astype(str))
        main_top5 = set(main_1deg.loc[main_1deg["main_1deg_top5"], "cell_id"].astype(str))
        main_top1 = set(main_1deg.loc[main_1deg["main_1deg_top1"], "cell_id"].astype(str))
        for label, half_set, main_set in [
            ("top_5pct_parent_overlap", halfdeg_parents_top5, main_top5),
            ("top_1pct_parent_overlap", halfdeg_parents_top1, main_top1),
        ]:
            overlap_rows.append(
                {
                    "comparison": label,
                    "halfdeg_parent_1deg_cells": len(half_set),
                    "main_1deg_cells": len(main_set),
                    "shared_parent_cells": len(half_set & main_set),
                    "jaccard": len(half_set & main_set) / len(half_set | main_set) if half_set or main_set else 0.0,
                    "fraction_main_captured": len(half_set & main_set) / len(main_set) if main_set else 0.0,
                }
            )
    overlap_df = pd.DataFrame(overlap_rows)
    overlap_out = out_dir / f"vascular_plants_global_mismatch_parent_overlap_{args.suffix}.csv"
    overlap_df.to_csv(overlap_out, index=False)

    report = out_dir / f"vascular_plants_global_mismatch_score_report_{args.suffix}.md"
    lines = [
        f"# Global Vascular-Plant 0.5-Degree Mismatch Scores ({args.suffix})",
        "",
        f"Input 0.5-degree grid: `{grid_path}`",
        f"WDPA coverage: `{wdpa_path}`",
        f"Climate directory: `{climate_dir}`",
        "",
        "Environmental layers were joined from the parent 1-degree cell unless sub-degree layers are provided in a later rerun.",
        "",
        "## Scenario Summary",
        "",
        "```csv",
        scenario_df.to_csv(index=False).strip(),
        "```",
        "",
        "## Parent-Cell Overlap With Main 1-Degree Analysis",
        "",
        "```csv",
        overlap_df.to_csv(index=False).strip() if not overlap_df.empty else "comparison,halfdeg_parent_1deg_cells,main_1deg_cells,shared_parent_cells,jaccard,fraction_main_captured",
        "```",
        "",
        "## Top Regions Among Top-5% 0.5-Degree Mismatch Cells",
        "",
        "```csv",
        region_summary.head(30).to_csv(index=False).strip(),
        "```",
        "",
        "## Top 0.5-Degree Cells",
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
        f"- `{overlap_out}`",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
