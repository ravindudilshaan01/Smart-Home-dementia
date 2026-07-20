"""Define cautious operational labels from personal baselines.

These labels describe sensor-derived routine patterns. They are not confirmed
symptoms, diagnoses, or clinical outcomes.

Behavioural rationale is informed by longitudinal room-transition research,
night-time care systems that distinguish bathroom trips from exit-door
activity, and studies of disruption to activity and mealtime routines. Exact
thresholds below are operational research definitions and require prospective
validation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class OperationalThresholds:
    night_active_p95: float
    night_transitions_p90: float
    night_span_p90: float
    inactivity_p90: float
    kitchen_duration_p25: float
    entrance_p95: float
    entrance_p99: float


def fit_operational_thresholds(
    baseline: pd.DataFrame,
) -> OperationalThresholds:
    """Fit all operational thresholds on baseline days only."""
    return OperationalThresholds(
        night_active_p95=float(baseline["night_active_minutes"].quantile(0.95)),
        night_transitions_p90=float(baseline["night_transitions"].quantile(0.90)),
        night_span_p90=float(baseline["night_activity_span"].quantile(0.90)),
        inactivity_p90=float(baseline["longest_daily_inactivity"].quantile(0.90)),
        kitchen_duration_p25=float(
            baseline["kitchen_total_duration"].quantile(0.25)
        ),
        entrance_p95=float(baseline["entrance_activity"].quantile(0.95)),
        entrance_p99=float(baseline["entrance_activity"].quantile(0.99)),
    )


def _rolling_hits(condition: pd.Series, window: int, required: int) -> pd.Series:
    return condition.astype(int).rolling(window, min_periods=window).sum().ge(required)


def build_operational_labels(
    daily: pd.DataFrame,
    baseline_days: int = 60,
) -> tuple[pd.DataFrame, OperationalThresholds]:
    """Create baseline-relative, persistent operational pattern labels.

    Label precedence is nocturnal disruption, exit-door activity,
    meal-routine disruption, sustained reduced activity, then normal routine.
    Independent boolean columns are retained so overlap is never hidden.
    """
    if len(daily) <= baseline_days:
        raise ValueError(
            f"Need more than {baseline_days} days; received {len(daily)}"
        )
    frame = daily.sort_values("date").reset_index(drop=True).copy()
    baseline = frame.iloc[:baseline_days]
    thresholds = fit_operational_thresholds(baseline)
    meal_columns = [
        "probable_breakfast", "probable_lunch", "probable_dinner"
    ]
    usual_meal_columns = [
        column for column in meal_columns if baseline[column].mean() >= 0.50
    ]
    frame["operational_missing_usual_meal_window"] = (
        frame[usual_meal_columns].eq(0).sum(axis=1)
        if usual_meal_columns
        else 0
    )

    nocturnal_candidate = (
        frame["night_active_minutes"].gt(thresholds.night_active_p95)
        & frame["night_transitions"].gt(thresholds.night_transitions_p90)
        & (
            frame["night_entrance_activity"].gt(0)
            | frame["night_activity_span"].gt(thresholds.night_span_p90)
        )
        & frame["night_only_bathroom_trip"].ne(1)
    )

    rolling_7_active = frame["total_active_minutes"].shift(1).rolling(
        7, min_periods=7
    ).mean()
    rolling_30_active = frame["total_active_minutes"].shift(1).rolling(
        30, min_periods=30
    ).mean()
    reduced_candidate = (
        rolling_7_active.lt(0.75 * rolling_30_active)
        & frame["longest_daily_inactivity"].gt(thresholds.inactivity_p90)
    )
    reduced_persistent = _rolling_hits(reduced_candidate, window=3, required=3)

    meal_candidate = (
        frame["operational_missing_usual_meal_window"].gt(0)
        & frame["kitchen_total_duration"].lt(thresholds.kitchen_duration_p25)
    )
    meal_persistent = _rolling_hits(meal_candidate, window=3, required=2)

    exit_candidate = frame["entrance_activity"].gt(thresholds.entrance_p95)
    exit_persistent = _rolling_hits(exit_candidate, window=3, required=2) | frame[
        "entrance_activity"
    ].gt(thresholds.entrance_p99)

    frame["nocturnal_routine_disruption"] = nocturnal_candidate
    frame["sustained_reduced_activity"] = reduced_persistent
    frame["meal_routine_disruption"] = meal_persistent
    frame["abnormal_exit_door_activity"] = exit_persistent

    conditions = [
        frame["nocturnal_routine_disruption"],
        frame["abnormal_exit_door_activity"],
        frame["meal_routine_disruption"],
        frame["sustained_reduced_activity"],
    ]
    choices = [
        "Nocturnal routine disruption",
        "Abnormal exit-door activity",
        "Meal-routine disruption",
        "Sustained reduced activity",
    ]
    frame["operational_label"] = np.select(
        conditions, choices, default="Normal routine"
    )
    frame.loc[: baseline_days - 1, "operational_label"] = "Baseline calibration"
    frame["scoring_period"] = np.where(
        frame.index < baseline_days, "baseline", "prospective"
    )
    return frame, thresholds


def thresholds_as_dict(thresholds: OperationalThresholds) -> dict[str, float]:
    """Serialize learned baseline thresholds."""
    return asdict(thresholds)
