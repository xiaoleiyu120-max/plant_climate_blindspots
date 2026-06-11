"""Build median climate-exposure tables across GCMs for each SSP and period."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"
MANIFEST_PATH = PROJECT_ROOT / "data_manifest" / "cmip6_5gcm_manifest.csv"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data_root = Path(config["local_data_dir"])
    processed_dir = data_root / "processed"

    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault((row["ssp"], row["period"]), []).append(row)

    outputs = []
    for (ssp, period), group in sorted(groups.items()):
        frames = []
        exposure_cols = []
        for row in group:
            label = f"{slug(row['gcm'])}_{ssp}_{period.replace('-', '_')}"
            path = processed_dir / f"climate_exposure_1deg_{label}.csv"
            if not path.exists():
                raise FileNotFoundError(path)
            df = pd.read_csv(path)[["lon_bin", "lat_bin", "cell_id", "climate_exposure"]].copy()
            col = f"climate_exposure_{slug(row['gcm'])}"
            df = df.rename(columns={"climate_exposure": col})
            exposure_cols.append(col)
            frames.append(df)

        merged = frames[0]
        for frame in frames[1:]:
            merged = merged.merge(frame, on=["lon_bin", "lat_bin", "cell_id"], how="outer")
        merged["gcm_count"] = merged[exposure_cols].notna().sum(axis=1)
        merged["climate_exposure"] = merged[exposure_cols].median(axis=1, skipna=True)
        merged["climate_exposure_iqr"] = merged[exposure_cols].quantile(0.75, axis=1) - merged[exposure_cols].quantile(0.25, axis=1)
        merged.loc[merged["gcm_count"] == 0, ["climate_exposure", "climate_exposure_iqr"]] = np.nan
        merged["climate_exposure_percentile"] = merged["climate_exposure"].rank(pct=True)
        merged["climate_source"] = f"WorldClim CMIP6 5-GCM median {ssp} {period}"
        out = processed_dir / f"climate_exposure_1deg_ensemble_5gcm_{ssp}_{period.replace('-', '_')}.csv"
        merged.to_csv(out, index=False)
        outputs.append(out)

    print("Built ensemble exposure tables:")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
