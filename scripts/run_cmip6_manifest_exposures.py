"""Build per-GCM climate exposure tables from the CMIP6 manifest."""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"
MANIFEST_PATH = PROJECT_ROOT / "data_manifest" / "cmip6_5gcm_manifest.csv"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def run(command: list[str]) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data_root = Path(config["local_data_dir"])
    current_zip = data_root / "raw/climate/worldclim/wc2.1_10m_bio.zip"
    if not current_zip.exists() or current_zip.stat().st_size == 0:
        raise FileNotFoundError(current_zip)

    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    built = []
    for row in rows:
        future_tif = data_root / row["relative_path"]
        if not future_tif.exists() or future_tif.stat().st_size == 0:
            raise FileNotFoundError(future_tif)
        expected = row["expected_bytes"].strip()
        if expected and future_tif.stat().st_size != int(expected):
            raise RuntimeError(f"{future_tif} has {future_tif.stat().st_size:,} bytes; expected {int(expected):,}")
        label = f"{slug(row['gcm'])}_{row['ssp']}_{row['period'].replace('-', '_')}"
        exposure_out = data_root / "processed" / f"climate_exposure_1deg_{label}.csv"
        run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "build_worldclim_exposure_1deg.py"),
                "--current-zip",
                str(current_zip),
                "--future-tif",
                str(future_tif),
                "--out",
                str(exposure_out),
            ]
        )
        built.append(exposure_out)

    print("Built exposure tables:")
    for path in built:
        print(path)


if __name__ == "__main__":
    main()
