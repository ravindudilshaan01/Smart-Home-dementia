"""Validate episode-derived routine proxies against CASAS annotations."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from digital_guardian.data_loader import load_casas_annotation_intervals
from digital_guardian.evaluation import validate_activity_proxies
from digital_guardian.features import sleep_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--residents", nargs="+", default=["aruba", "cairo", "milan"]
    )
    parser.add_argument("--external-dir", type=Path, default=Path("data/external"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("artifacts/metrics"))
    args = parser.parse_args()
    args.metrics_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for resident in args.residents:
        annotation_path = args.external_dir / f"{resident}.txt"
        episode_path = args.interim_dir / f"{resident}_episodes_gap5.parquet"
        if not annotation_path.exists():
            results.append(
                pd.DataFrame(
                    [
                        {
                            "resident": resident,
                            "activity_group": "all",
                            "status": "not_evaluable",
                            "reason": f"Missing {annotation_path}",
                        }
                    ]
                )
            )
            continue
        annotations = load_casas_annotation_intervals(annotation_path)
        episodes = pd.read_parquet(episode_path)
        sleep = sleep_features(episodes)
        validation = validate_activity_proxies(annotations, episodes, sleep)
        validation.insert(0, "resident", resident)
        results.append(validation)
        annotations.to_parquet(
            args.interim_dir / f"{resident}_activity_annotations.parquet",
            index=False,
        )

    summary = pd.concat(results, ignore_index=True)
    summary.to_csv(args.metrics_dir / "activity_proxy_validation.csv", index=False)
    print(summary.to_string(index=False))
    print(
        "\nThese metrics assess routine-proxy recovery, not dementia detection "
        "or clinical accuracy."
    )


if __name__ == "__main__":
    main()
