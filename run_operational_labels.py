"""Create cautious operational pattern labels from the Aruba baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from digital_guardian.labels import (
    build_operational_labels,
    thresholds_as_dict,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resident", default="aruba")
    parser.add_argument("--baseline-days", type=int, default=60)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("artifacts/metrics"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    daily = pd.read_parquet(
        args.processed_dir / f"{args.resident}_daily_features.parquet"
    )
    labelled, thresholds = build_operational_labels(daily, args.baseline_days)
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    labelled.to_parquet(
        args.metrics_dir / f"{args.resident}_operational_labels.parquet",
        index=False,
    )
    prospective = labelled.loc[labelled["scoring_period"].eq("prospective")]
    distribution = (
        prospective["operational_label"]
        .value_counts()
        .rename_axis("operational_label")
        .reset_index(name="days")
    )
    distribution["fraction"] = distribution["days"] / len(prospective)
    distribution.to_csv(
        args.metrics_dir / f"{args.resident}_operational_label_distribution.csv",
        index=False,
    )
    (args.metrics_dir / f"{args.resident}_operational_thresholds.json").write_text(
        json.dumps(thresholds_as_dict(thresholds), indent=2), encoding="utf-8"
    )
    print(distribution.to_string(index=False))


if __name__ == "__main__":
    main()
