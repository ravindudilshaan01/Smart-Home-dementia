"""Build episode-based and longitudinal features for each CASAS resident."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from digital_guardian.episodes import (
    DEFAULT_GAP_MINUTES,
    build_room_episodes,
    build_transitions,
    compare_gap_thresholds,
)
from digital_guardian.features import build_daily_feature_table

RESIDENTS = ("aruba", "cairo", "milan")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("artifacts/metrics"))
    parser.add_argument("--gap-minutes", type=int, default=DEFAULT_GAP_MINUTES)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    threshold_results = []

    for resident in RESIDENTS:
        path = args.interim_dir / f"{resident}_clean.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing cleaned dataset: {path}")
        events = pd.read_parquet(path)

        comparison = compare_gap_thresholds(events)
        comparison.insert(0, "resident", resident)
        threshold_results.append(comparison)

        episodes = build_room_episodes(events, args.gap_minutes)
        transitions = build_transitions(episodes)
        daily = build_daily_feature_table(episodes, transitions)

        episodes.to_parquet(
            args.interim_dir / f"{resident}_episodes_gap{args.gap_minutes}.parquet",
            index=False,
        )
        transitions.to_parquet(
            args.interim_dir / f"{resident}_transitions_gap{args.gap_minutes}.parquet",
            index=False,
        )
        daily.to_parquet(
            args.processed_dir / f"{resident}_daily_features.parquet",
            index=False,
        )
        print(
            f"{resident}: {len(events):,} events -> {len(episodes):,} episodes "
            f"-> {len(transitions):,} transitions -> {len(daily):,} daily rows"
        )

    comparison_table = pd.concat(threshold_results, ignore_index=True)
    comparison_table.to_csv(
        args.metrics_dir / "episode_gap_threshold_comparison.csv", index=False
    )
    print("\nEpisode gap comparison:")
    print(comparison_table.to_string(index=False))


if __name__ == "__main__":
    main()
