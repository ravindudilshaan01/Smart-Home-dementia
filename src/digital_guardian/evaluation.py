"""Evaluate routine proxies and prospective anomaly scores."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


ANNOTATION_GROUPS = {
    "meal_preparation": re.compile(
        r"meal.?preparation|breakfast|lunch|dinner", re.I
    ),
    "eating": re.compile(r"^eating$", re.I),
    "cooking": re.compile(r"kitchen.?activity|cooking", re.I),
    "leaving_home": re.compile(r"leave.?home|leaving.?home", re.I),
    "sleeping": re.compile(r"sleep", re.I),
}


def annotation_availability(events: pd.DataFrame) -> dict[str, object]:
    """Report whether activity-proxy validation is possible."""
    if "activity_label" not in events:
        return {
            "status": "not_evaluable",
            "reason": "The source has no activity_label column.",
            "annotation_coverage": None,
        }
    coverage = float(events["activity_label"].notna().mean())
    return {
        "status": "evaluable" if coverage > 0 else "not_evaluable",
        "reason": "" if coverage > 0 else "The activity_label column is empty.",
        "annotation_coverage": coverage,
    }


def anomaly_score_summary(
    scored: pd.DataFrame,
    baseline_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize score distributions and cross-method rank agreement."""
    score_columns = [
        column for column in scored if column.endswith("_anomaly_score")
    ]
    baseline = scored.iloc[:baseline_days]
    prospective = scored.iloc[baseline_days:]
    rows = []
    for column in score_columns:
        threshold = baseline[column].quantile(0.95)
        rows.append(
            {
                "method": column.removesuffix("_anomaly_score"),
                "baseline_p95_threshold": threshold,
                "prospective_mean_score": prospective[column].mean(),
                "prospective_median_score": prospective[column].median(),
                "prospective_p95_score": prospective[column].quantile(0.95),
                "prospective_flagged_days": int(prospective[column].gt(threshold).sum()),
                "prospective_flagged_fraction": prospective[column].gt(threshold).mean(),
            }
        )
    correlation = prospective[score_columns].corr(method="spearman")
    return pd.DataFrame(rows), correlation


def _overlap_flags(
    left: pd.DataFrame,
    right: pd.DataFrame,
    tolerance_minutes: int = 5,
) -> pd.Series:
    """Return whether each left interval overlaps any right interval."""
    tolerance = pd.Timedelta(minutes=tolerance_minutes)
    right_records = list(
        right[["start_time", "end_time"]].sort_values("start_time").itertuples(
            index=False, name=None
        )
    )
    flags = []
    for start, end in left[["start_time", "end_time"]].itertuples(
        index=False, name=None
    ):
        flags.append(
            any(
                candidate_start <= end + tolerance
                and candidate_end >= start - tolerance
                for candidate_start, candidate_end in right_records
            )
        )
    return pd.Series(flags, index=left.index, dtype=bool)


def validate_activity_proxies(
    annotations: pd.DataFrame,
    episodes: pd.DataFrame,
    sleep: pd.DataFrame,
) -> pd.DataFrame:
    """Measure temporal agreement between proxies and activity annotations.

    Results validate event processing only. They must not be interpreted as
    dementia-related performance.
    """
    kitchen = episodes.loc[
        episodes["room"].str.casefold().eq("kitchen")
        & episodes["duration_minutes"].ge(5)
        & episodes["event_count"].ge(3),
        ["start_time", "end_time"],
    ]
    entrance = episodes.loc[
        episodes["room"].str.casefold().eq("outsidedoor"),
        ["start_time", "end_time"],
    ]
    sleep_proxy = sleep.rename(
        columns={
            "estimated_sleep_start": "start_time",
            "estimated_wake_time": "end_time",
        }
    )[["start_time", "end_time"]].dropna()
    proxies = {
        "meal_preparation": kitchen,
        "eating": kitchen,
        "cooking": kitchen,
        "leaving_home": entrance,
        "sleeping": sleep_proxy,
    }
    rows = []
    for group, pattern in ANNOTATION_GROUPS.items():
        truth = annotations.loc[
            annotations["activity"].str.contains(pattern),
            ["start_time", "end_time"],
        ]
        predicted = proxies[group]
        if truth.empty:
            rows.append(
                {
                    "activity_group": group,
                    "status": "not_evaluable",
                    "annotation_intervals": 0,
                    "proxy_intervals": len(predicted),
                    "annotation_recall": None,
                    "proxy_precision": None,
                }
            )
            continue
        recalled = _overlap_flags(truth, predicted).mean() if len(predicted) else 0
        precision = _overlap_flags(predicted, truth).mean() if len(predicted) else None
        rows.append(
            {
                "activity_group": group,
                "status": "evaluated",
                "annotation_intervals": len(truth),
                "proxy_intervals": len(predicted),
                "annotation_recall": recalled,
                "proxy_precision": precision,
            }
        )
    return pd.DataFrame(rows)


def expanding_window_splits(
    dates: pd.Series,
    fold_config: list[dict[str, int]],
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Build non-shuffled date-grouped expanding-window splits."""
    unique_dates = pd.Series(pd.to_datetime(dates).sort_values().unique())
    date_rank = {date: rank + 1 for rank, date in enumerate(unique_dates)}
    ranks = pd.to_datetime(dates).map(date_rank).to_numpy()
    splits = []
    for fold_number, fold in enumerate(fold_config, 1):
        train = np.flatnonzero(ranks <= fold["train_end_day"])
        test = np.flatnonzero(
            (ranks >= fold["test_start_day"]) & (ranks <= fold["test_end_day"])
        )
        if len(train) and len(test):
            assert pd.to_datetime(dates.iloc[train]).max() < pd.to_datetime(
                dates.iloc[test]
            ).min()
            splits.append((train, test, fold_number))
    return splits


def assert_leakage_safe_features(
    feature_names: list[str],
    target_names: list[str],
) -> None:
    """Reject target columns and explicitly future-looking feature names."""
    overlap = set(feature_names) & set(target_names)
    future = [
        feature
        for feature in feature_names
        if any(token in feature.casefold() for token in ("future", "lead_", "target"))
    ]
    if overlap or future:
        raise ValueError(
            f"Leakage-prone features: {sorted(overlap | set(future))}"
        )


def multilabel_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    probability: np.ndarray,
    target_names: list[str],
    **context: object,
) -> pd.DataFrame:
    """Compute per-target metrics without using plain accuracy."""
    rows = []
    for index, target in enumerate(target_names):
        y_true = truth[:, index]
        y_pred = prediction[:, index]
        tn, fp, fn, tp = confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).ravel()
        rows.append(
            {
                **context,
                "target": target,
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
                "false_positive_rate": fp / (fp + tn) if fp + tn else np.nan,
                "false_negative_rate": fn / (fn + tp) if fn + tp else np.nan,
                "pr_auc": average_precision_score(y_true, probability[:, index]),
                "support": int(y_true.sum()),
            }
        )
    return pd.DataFrame(rows)
