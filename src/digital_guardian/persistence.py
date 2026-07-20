"""Temporal decision layer for repeated operational behavioural deviations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

PersistenceLevel = Literal["normal", "isolated", "emerging", "persistent"]


@dataclass(frozen=True)
class PersistenceConfig:
    probability_threshold: float
    window_days: int
    emerging_count: int
    persistent_count: int
    minimum_mean_probability: float = 0.0


def _consecutive(flags: pd.Series, dates: pd.Series) -> pd.Series:
    values, result, run = flags.astype(int).to_numpy(), [], 0
    date_values = pd.to_datetime(dates).to_numpy()
    for index, value in enumerate(values):
        contiguous = index == 0 or (
            pd.Timestamp(date_values[index]) - pd.Timestamp(date_values[index - 1])
        ).days == 1
        run = run + 1 if value and contiguous else (1 if value else 0)
        result.append(run)
    return pd.Series(result, index=flags.index, dtype=int)


def _slope(values: pd.Series) -> float:
    clean = values.astype(float).dropna().to_numpy()
    return float(np.polyfit(np.arange(len(clean)), clean, 1)[0]) if len(clean) > 1 else 0.0


def add_persistence_features(
    predictions: pd.DataFrame,
    *,
    probability_column: str,
    config: PersistenceConfig,
) -> pd.DataFrame:
    """Add rolling, consecutive, trend, and temporal status features."""
    required = {"resident_id", "date", probability_column}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = predictions.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["resident_id", "date"]).reset_index(drop=True)
    prefix = probability_column.removesuffix("_probability")
    flag_column = f"{prefix}_daily_flag"
    df[flag_column] = df[probability_column].ge(config.probability_threshold).astype(int)
    grouped = df.groupby("resident_id", group_keys=False)
    for days in (5, 7, 14):
        df[f"{prefix}_positive_count_{days}d"] = grouped[flag_column].transform(
            lambda values, size=days: values.rolling(size, min_periods=1).sum()
        ).astype(int)
    df[f"{prefix}_mean_probability_5d"] = grouped[probability_column].transform(
        lambda values: values.rolling(5, min_periods=1).mean()
    )
    df[f"{prefix}_max_probability_5d"] = grouped[probability_column].transform(
        lambda values: values.rolling(5, min_periods=1).max()
    )
    df[f"{prefix}_trend_slope_7d"] = grouped[probability_column].transform(
        lambda values: values.rolling(7, min_periods=1).apply(_slope, raw=False)
    )
    consecutive = pd.Series(0, index=df.index, dtype=int)
    for _, group in df.groupby("resident_id", sort=False):
        consecutive.loc[group.index] = _consecutive(
            group[flag_column], group["date"]
        ).to_numpy()
    df[f"{prefix}_consecutive_positive_days"] = consecutive
    df[f"{prefix}_consecutive_days"] = df[f"{prefix}_consecutive_positive_days"]
    count_column = f"{prefix}_positive_count_{config.window_days}d"
    mean_window = grouped[probability_column].transform(
        lambda values: values.rolling(config.window_days, min_periods=1).mean()
    )
    persistent = df[count_column].ge(config.persistent_count) & mean_window.ge(
        config.minimum_mean_probability
    )
    emerging = df[count_column].ge(config.emerging_count)
    df[f"{prefix}_persistence_level"] = np.select(
        [persistent, emerging, df[flag_column].eq(1)],
        ["persistent", "emerging", "isolated"],
        default="normal",
    )
    df[f"{prefix}_persistent_flag"] = persistent.astype(int)
    return df


def temporal_status(
    *, daily_probability: float, persistence_level: str, severe_safety_event: bool = False
) -> dict[str, str]:
    """Return cautious user-facing temporal status and message."""
    if severe_safety_event:
        return {"status": "immediate_safety_alert", "message":
                "A safety-relevant event requires immediate caregiver review."}
    messages = {
        "persistent": ("persistent_concern",
            "A persistent dementia-relevant behavioural concern has been detected."),
        "emerging": ("emerging_pattern",
            "A repeated deviation is emerging. Continue monitoring."),
        "isolated": ("isolated_deviation",
            "One unusual day was detected. No persistent pattern is established."),
        "normal": ("normal", "No significant behavioural deviation was detected."),
    }
    status, message = messages.get(persistence_level, messages["normal"])
    return {"status": status, "message": message}
