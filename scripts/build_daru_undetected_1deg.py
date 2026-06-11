"""Reduce Daru 2024 plant diversity rasters to the project 1-degree grid.

The benchmark is defined as the positive residual between the random-forest
extrapolated richness raster and the empirical plant-richness raster from the
Dryad archive. The upper 5% of this residual is used as a Daru-style
undetected-diversity comparison layer.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform


PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "raw" / "benchmark"
RESULTS = PROJECT / "results"
OUT_DIR = RAW / "daru_extracted"


DARU_ZIP = RAW / "DRYAD_DATA.zip"
RF_EXT = "DRYAD_DATA/RESULTS/randomforest/wag4/YES_VERT/model_results/richness/richness_ext.tif"
EMP_RICHNESS = "DRYAD_DATA/RESULTS/PLANTS/wag4/plant_richness.tif"
RF_EXT_LOCAL = OUT_DIR / "daru_rf_richness_ext.tif"
EMP_LOCAL = OUT_DIR / "daru_empirical_plant_richness.tif"


def extract_rasters() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if RF_EXT_LOCAL.exists() and EMP_LOCAL.exists():
        return
    if not DARU_ZIP.exists():
        raise FileNotFoundError(DARU_ZIP)
    with zipfile.ZipFile(DARU_ZIP) as zf:
        RF_EXT_LOCAL.write_bytes(zf.read(RF_EXT))
        EMP_LOCAL.write_bytes(zf.read(EMP_RICHNESS))


def sample_raster(path: Path, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    with rasterio.open(path) as src:
        xs, ys = transform("EPSG:4326", src.crs, lon.tolist(), lat.tolist())
        values = np.array([v[0] for v in src.sample(zip(xs, ys))], dtype="float64")
        nodata = src.nodata
        if nodata is not None and not np.isnan(nodata):
            values[values == nodata] = np.nan
        values[~np.isfinite(values)] = np.nan
        return values


def percentile_rank(values: pd.Series) -> pd.Series:
    return values.rank(method="average", pct=True)


def main() -> None:
    extract_rasters()
    RESULTS.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(RESULTS / "global_mismatch_sensitivity_cells.csv")
    if "median_mismatch_score" not in cells.columns and "median_full_score" in cells.columns:
        cells["median_mismatch_score"] = cells["median_full_score"]
    lon = cells["lon_bin"].astype(float).to_numpy() + 0.5
    lat = cells["lat_bin"].astype(float).to_numpy() + 0.5

    rf_ext = sample_raster(RF_EXT_LOCAL, lon, lat)
    empirical = sample_raster(EMP_LOCAL, lon, lat)
    residual = rf_ext - empirical
    positive_residual = np.where(np.isfinite(residual), np.maximum(residual, 0), np.nan)

    out = cells[["cell_id", "lon_bin", "lat_bin", "region", "threshold_class", "median_mismatch_score"]].copy()
    out["daru_rf_extrapolated_richness"] = rf_ext
    out["daru_empirical_plant_richness"] = empirical
    out["daru_undetected_residual"] = residual
    out["daru_positive_undetected_residual"] = positive_residual
    out["undetected_diversity_percentile"] = percentile_rank(pd.Series(positive_residual))
    out["daru_top5_undetected_residual"] = out["undetected_diversity_percentile"].ge(0.95)

    out.to_csv(RAW / "daru_undetected_1deg.csv", index=False)
    out.to_csv(RESULTS / "daru_undetected_1deg_benchmark.csv", index=False)

    summary = pd.DataFrame(
        [
            {
                "metric": "sampled_1deg_cells",
                "value": int(out["daru_positive_undetected_residual"].notna().sum()),
            },
            {
                "metric": "top5_daru_undetected_cells",
                "value": int(out["daru_top5_undetected_residual"].sum()),
            },
            {
                "metric": "median_positive_undetected_residual",
                "value": float(np.nanmedian(positive_residual)),
            },
            {
                "metric": "max_positive_undetected_residual",
                "value": float(np.nanmax(positive_residual)),
            },
            {
                "metric": "definition",
                "value": "Derived benchmark from Daru 2024 Dryad rasters (DOI: 10.5061/dryad.5x69p8d9w): RF extrapolated plant richness minus empirical plant richness; upper 5% positive residual used as Daru-style benchmark",
            },
            {
                "metric": "dryad_dataset_doi",
                "value": "10.5061/dryad.5x69p8d9w",
            },
            {
                "metric": "source_rasters",
                "value": f"{RF_EXT}; {EMP_RICHNESS}",
            },
        ]
    )
    summary.to_csv(RESULTS / "daru_undetected_1deg_benchmark_summary.csv", index=False)
    print(RAW / "daru_undetected_1deg.csv")


if __name__ == "__main__":
    main()
