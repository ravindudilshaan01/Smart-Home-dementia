"""Run prospective resident-specific statistical anomaly scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from digital_guardian.evaluation import anomaly_score_summary
from digital_guardian.models import fit_anomaly_models, score_anomalies


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resident", default="aruba")
    parser.add_argument("--baseline-days", type=int, default=60)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("artifacts/metrics"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    daily = pd.read_parquet(
        args.processed_dir / f"{args.resident}_daily_features.parquet"
    ).sort_values("date").reset_index(drop=True)
    if len(daily) <= args.baseline_days:
        raise ValueError("No prospective period remains after baseline training")

    baseline = daily.iloc[: args.baseline_days]
    models = fit_anomaly_models(baseline)
    scores = score_anomalies(models, daily)
    scored = pd.concat(
        [daily[["resident", "date"]], scores],
        axis=1,
    )
    scored["period"] = "prospective"
    scored.loc[: args.baseline_days - 1, "period"] = "baseline"
    summary, correlation = anomaly_score_summary(scored, args.baseline_days)

    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, args.models_dir / f"{args.resident}_anomaly_models.joblib")
    scored.to_parquet(
        args.metrics_dir / f"{args.resident}_prospective_anomaly_scores.parquet",
        index=False,
    )
    summary.to_csv(
        args.metrics_dir / f"{args.resident}_anomaly_method_summary.csv",
        index=False,
    )
    correlation.to_csv(
        args.metrics_dir / f"{args.resident}_anomaly_score_correlations.csv"
    )
    manifest = {
        "resident": args.resident,
        "baseline_days": args.baseline_days,
        "baseline_start": str(daily.iloc[0]["date"]),
        "baseline_end": str(daily.iloc[args.baseline_days - 1]["date"]),
        "prospective_start": str(daily.iloc[args.baseline_days]["date"]),
        "prospective_end": str(daily.iloc[-1]["date"]),
        "features": models.feature_names,
        "interpretation": "Scores are statistical anomaly scores, not dementia probabilities.",
    }
    (args.metrics_dir / f"{args.resident}_anomaly_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
