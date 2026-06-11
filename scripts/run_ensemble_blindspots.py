"""Build taxon blindspot outputs for 5-GCM ensemble climate exposure."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"

COMBOS = [
    ("ssp245", "2041_2060"),
    ("ssp245", "2061_2080"),
    ("ssp585", "2041_2060"),
    ("ssp585", "2061_2080"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taxon-label", default="orchidaceae")
    parser.add_argument(
        "--taxon-grid",
        default=None,
        help="Optional taxon grid metrics CSV. Defaults to the Orchidaceae grid configured in config.json.",
    )
    return parser.parse_args()


def run(command: list[str]) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    args = parse_args()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data_root = Path(config["local_data_dir"])
    for ssp, period in COMBOS:
        exposure = data_root / "processed" / f"climate_exposure_1deg_ensemble_5gcm_{ssp}_{period}.csv"
        if not exposure.exists():
            raise FileNotFoundError(exposure)
        label = f"{args.taxon_label}_ensemble_5gcm_{ssp}_{period}"
        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "build_climate_blindspots.py"),
            "--taxon-label",
            label,
            "--climate",
            str(exposure),
        ]
        if args.taxon_grid:
            command.extend(["--taxon-grid", args.taxon_grid])
        run(command)


if __name__ == "__main__":
    main()
