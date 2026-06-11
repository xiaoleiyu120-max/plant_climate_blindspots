"""Build a 1-degree WorldClim climate-exposure table.

This script is tailored to the first-pass WorldClim setup:

- current BIO variables are separate GeoTIFFs from `wc2.1_10m_bio.zip`;
- future BIO variables are a multi-band CMIP6 bioclimatic GeoTIFF;
- output is a 1-degree grid table compatible with `build_climate_blindspots.py`.

The reader uses rasterio when available and falls back to tifffile for standard
north-up GeoTIFFs.
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"
BIO_VARIABLES = [1, 5, 12, 15]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current-zip", default=None)
    parser.add_argument("--future-tif", default=None)
    parser.add_argument("--variables", default="1,5,12,15")
    parser.add_argument("--out", default=None)
    return parser.parse_args()


def default_grid(lat_min: int, lat_max: int) -> pd.DataFrame:
    rows = []
    for lon in range(-180, 180):
        for lat in range(lat_min, lat_max):
            rows.append(
                {
                    "lon_bin": float(lon),
                    "lat_bin": float(lat),
                    "cell_id": f"{lon}_{lat}",
                    "lon": lon + 0.5,
                    "lat": lat + 0.5,
                }
            )
    return pd.DataFrame(rows)


def extract_current_zip(current_zip: Path, extract_dir: Path) -> Path:
    marker = extract_dir / ".complete"
    if marker.exists():
        return extract_dir
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(current_zip) as archive:
        archive.extractall(extract_dir)
    marker.write_text("ok\n", encoding="utf-8")
    return extract_dir


def sample_with_rasterio(path: Path, points: list[tuple[float, float]], band: int = 1) -> np.ndarray:
    import rasterio

    with rasterio.open(path) as src:
        values = np.array([value[0] for value in src.sample(points, indexes=band)], dtype=float)
        nodata = src.nodata
    if nodata is not None:
        values = np.where(values == nodata, np.nan, values)
    return values


def tifffile_georef(page) -> tuple[float, float, float, float, float | None]:
    tags = page.tags
    scale = tags["ModelPixelScaleTag"].value
    tie = tags["ModelTiepointTag"].value
    pixel_width = float(scale[0])
    pixel_height = float(scale[1])
    x_origin = float(tie[3] - tie[0] * pixel_width)
    y_origin = float(tie[4] + tie[1] * pixel_height)
    nodata = None
    if "GDAL_NODATA" in tags:
        raw = tags["GDAL_NODATA"].value
        try:
            nodata = float(raw)
        except Exception:
            nodata = None
    return x_origin, y_origin, pixel_width, pixel_height, nodata


def sample_with_tifffile(path: Path, points: list[tuple[float, float]], band: int = 1) -> np.ndarray:
    import tifffile

    with tifffile.TiffFile(path) as tif:
        arr = tif.asarray()
        page = tif.pages[0]
        x_origin, y_origin, pixel_width, pixel_height, nodata = tifffile_georef(page)
    if arr.ndim == 3:
        # WorldClim CMIP6 stores BIO bands as samples in the last dimension
        # when read with tifffile: (y, x, 19). Some other readers expose
        # rasters as (band, y, x), so keep that as a fallback.
        if arr.shape[-1] >= band and arr.shape[0] != arr.shape[-1]:
            band_arr = arr[:, :, band - 1]
        elif arr.shape[0] >= band:
            band_arr = arr[band - 1]
        else:
            raise ValueError(f"Cannot select band {band} from {path} with shape {arr.shape}")
    else:
        if band != 1:
            raise ValueError(f"Cannot select band {band} from single-band raster {path}")
        band_arr = arr

    height, width = band_arr.shape
    out = np.full(len(points), np.nan, dtype=float)
    for i, (lon, lat) in enumerate(points):
        col = math.floor((lon - x_origin) / pixel_width)
        row = math.floor((y_origin - lat) / pixel_height)
        if 0 <= row < height and 0 <= col < width:
            value = float(band_arr[row, col])
            if (nodata is not None and value == nodata) or value < -1e20:
                out[i] = np.nan
            else:
                out[i] = value
    return out


def sample_raster(path: Path, points: list[tuple[float, float]], band: int = 1) -> np.ndarray:
    try:
        return sample_with_rasterio(path, points, band)
    except ModuleNotFoundError:
        return sample_with_tifffile(path, points, band)


def zscore(values: np.ndarray) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=float)
    finite = np.isfinite(values)
    if finite.any():
        sd = np.nanstd(values[finite])
        out[finite] = (values[finite] - np.nanmean(values[finite])) / (sd if sd else 1)
    return out


def main() -> None:
    args = parse_args()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data_root = Path(config["local_data_dir"])
    defaults = config["analysis_defaults"]
    variables = [int(value.strip()) for value in args.variables.split(",") if value.strip()]

    current_zip = Path(args.current_zip) if args.current_zip else data_root / "raw/climate/worldclim/wc2.1_10m_bio.zip"
    future_tif = Path(args.future_tif) if args.future_tif else data_root / "raw/climate/worldclim/cmip6/10m/MRI-ESM2-0/ssp245/wc2.1_10m_bioc_MRI-ESM2-0_ssp245_2041-2060.tif"
    out = Path(args.out) if args.out else data_root / "processed/climate_exposure_1deg_mri_esm2_0_ssp245_2041_2060.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    if not current_zip.exists():
        raise FileNotFoundError(current_zip)
    if not future_tif.exists():
        raise FileNotFoundError(future_tif)

    current_dir = extract_current_zip(current_zip, data_root / "raw/climate/worldclim/wc2.1_10m_bio")
    grid = default_grid(defaults["latitude_min"], defaults["latitude_max"])
    points = list(zip(grid["lon"].astype(float), grid["lat"].astype(float)))
    data = grid[["lon_bin", "lat_bin", "cell_id"]].copy()
    z_deltas = []

    for bio in variables:
        current_tif = current_dir / f"wc2.1_10m_bio_{bio}.tif"
        if not current_tif.exists():
            raise FileNotFoundError(current_tif)
        current = sample_raster(current_tif, points, band=1)
        future = sample_raster(future_tif, points, band=bio)
        delta = future - current
        data[f"bio{bio}_current"] = current
        data[f"bio{bio}_future"] = future
        data[f"bio{bio}_delta"] = delta
        z_deltas.append(zscore(delta))

    z_stack = np.vstack(z_deltas)
    data["climate_exposure"] = np.sqrt(np.nanmean(z_stack**2, axis=0))
    data["climate_exposure_percentile"] = data["climate_exposure"].rank(pct=True)
    data["climate_source"] = f"WorldClim v2.1 current + CMIP6 {future_tif.name} 10m"
    data.to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
