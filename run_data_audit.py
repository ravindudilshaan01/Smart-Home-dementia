"""Audit and clean Aruba, Cairo, and Milan CASAS event datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

from digital_guardian.audit import audit_events, save_audit
from digital_guardian.cleaning import clean_events
from digital_guardian.data_loader import load_casas_csv

RESIDENTS = {
    "aruba": "Main modelling",
    "cairo": "External analysis",
    "milan": "External analysis",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("artifacts/metrics"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    missing = [
        args.raw_dir / f"{resident}.csv"
        for resident in RESIDENTS
        if not (args.raw_dir / f"{resident}.csv").exists()
    ]
    if missing:
        paths = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"Required raw datasets are missing:\n{paths}")

    args.interim_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for resident, use in RESIDENTS.items():
        raw = load_casas_csv(args.raw_dir / f"{resident}.csv", resident)
        results.append(audit_events(raw, resident, use))
        cleaned = clean_events(raw)
        cleaned.to_parquet(
            args.interim_dir / f"{resident}_clean.parquet",
            index=False,
            compression="snappy",
        )

    summary = save_audit(results, args.metrics_dir)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
