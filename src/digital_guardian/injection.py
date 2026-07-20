"""Controlled daily-feature scenarios with explicit severity and hard negatives."""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_COLUMNS = [
    "nocturnal_routine_disruption",
    "meal_routine_disruption",
    "sustained_reduced_activity",
    "abnormal_exit_door_activity",
]
SEVERITIES = ("mild", "moderate", "severe")


def _label(
    frame: pd.DataFrame,
    source: str,
    scenario: str,
    severity: str,
    targets: tuple[int, int, int, int],
    duration_days: int,
) -> pd.DataFrame:
    output = frame.copy()
    output["source"] = source
    output["scenario"] = scenario
    output["severity"] = severity
    output["scenario_duration_days"] = duration_days
    output["ground_truth_status"] = (
        "unchanged_reference_not_clinically_confirmed"
        if source == "real_normal"
        else "controlled_feature_injection"
    )
    for column, value in zip(TARGET_COLUMNS, targets):
        output[column] = value
    return output


def _quantile(baseline: pd.DataFrame, column: str, probability: float) -> float:
    return float(baseline[column].quantile(probability))


def build_controlled_anomaly_dataset(
    daily: pd.DataFrame,
    baseline_days: int = 60,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Create multi-severity positive scenarios and difficult negative cases.

    All scenarios are daily-feature perturbations. ``group_id`` binds every
    derivative of one resident-day so grouped temporal validation cannot place
    related rows in different folds.
    """
    if len(daily) <= baseline_days:
        raise ValueError("Controlled injection needs days after the baseline")
    ordered = daily.sort_values("date").reset_index(drop=True).copy()
    baseline = ordered.iloc[:baseline_days]
    rng = np.random.default_rng(random_seed)
    outputs: list[pd.DataFrame] = []

    outputs.append(
        _label(
            ordered, "real_normal", "unchanged_reference", "none",
            (0, 0, 0, 0), 1,
        )
    )

    # Nocturnal disruption: short unusual activity, repeated transitions, then
    # prolonged activity with entrance use. Only the severe scenario overlaps
    # the exit-door target intentionally.
    nocturnal_settings = {
        "mild": (0.90, 0.85, 1.05, 0, 0.90, 1),
        "moderate": (0.95, 0.95, 1.15, 0, 0.75, 2),
        "severe": (0.99, 0.99, 1.35, 2, 0.55, 3),
    }
    for severity, (active_q, transition_q, multiplier, entrance, sleep_factor, duration) in nocturnal_settings.items():
        scenario = ordered.copy()
        scenario["night_active_minutes"] = np.maximum(
            scenario["night_active_minutes"],
            _quantile(baseline, "night_active_minutes", active_q)
            * rng.uniform(multiplier, multiplier + 0.10, len(ordered)),
        )
        scenario["night_transitions"] = np.maximum(
            scenario["night_transitions"],
            _quantile(baseline, "night_transitions", transition_q)
            * rng.uniform(multiplier, multiplier + 0.10, len(ordered)),
        )
        scenario["night_activity_span"] = np.maximum(
            scenario["night_activity_span"],
            _quantile(baseline, "night_activity_span", active_q) * multiplier,
        )
        scenario["night_entrance_activity"] = np.maximum(
            scenario["night_entrance_activity"], entrance
        )
        scenario["entrance_activity"] += entrance
        scenario["estimated_sleep_duration"] *= sleep_factor
        scenario["night_only_bathroom_trip"] = 0
        outputs.append(
            _label(
                scenario,
                "injected_nocturnal",
                f"nocturnal_{severity}",
                severity,
                (1, 0, 0, int(severity == "severe")),
                duration,
            )
        )

    # Meal disruption uses several coupled changes and explicit persistence.
    meal_settings = {
        "mild": (0.85, 1.35, 1, 1),
        "moderate": (0.55, 1.80, 2, 2),
        "severe": (0.20, 2.50, 3, 3),
    }
    for severity, (duration_factor, variability_factor, missing, duration_days) in meal_settings.items():
        scenario = ordered.copy()
        if severity == "mild":
            scenario["probable_breakfast"] = 0
            scenario["meal_session_count"] = np.maximum(
                0, scenario["meal_session_count"] - 1
            )
        elif severity == "moderate":
            scenario[["probable_breakfast", "probable_lunch"]] = 0
            scenario["meal_session_count"] = np.maximum(
                0, scenario["meal_session_count"] - 2
            )
        else:
            scenario[["probable_breakfast", "probable_lunch", "probable_dinner"]] = 0
            scenario["meal_session_count"] = 0
        scenario["probable_meal_window_count"] = scenario[
            ["probable_breakfast", "probable_lunch", "probable_dinner"]
        ].sum(axis=1)
        scenario["missing_usual_meal_window"] = missing
        scenario["operational_missing_usual_meal_window"] = missing
        scenario["kitchen_total_duration"] *= duration_factor
        scenario["meal_time_variability"] = (
            scenario["meal_time_variability"].fillna(
                baseline["meal_time_variability"].median()
            )
            * variability_factor
            + rng.uniform(5, 20, len(ordered))
        )
        outputs.append(
            _label(
                scenario,
                "injected_meal_disruption",
                f"meal_{severity}",
                severity,
                (0, 1, 0, 0),
                duration_days,
            )
        )

    # Sustained reduced activity at approximately 10%, 25%, and 45% decline.
    reduced_settings = {
        "mild": (0.90, 1.05, 1),
        "moderate": (0.75, 1.15, 2),
        "severe": (0.55, 1.35, 3),
    }
    for severity, (activity_factor, inactivity_factor, duration) in reduced_settings.items():
        scenario = ordered.copy()
        scenario["total_active_minutes"] *= activity_factor
        scenario["total_transitions"] *= activity_factor
        scenario["longest_daily_inactivity"] = np.maximum(
            scenario["longest_daily_inactivity"],
            _quantile(baseline, "longest_daily_inactivity", 0.90)
            * inactivity_factor,
        )
        scenario["unique_rooms"] = np.maximum(
            1, np.floor(scenario["unique_rooms"] * activity_factor)
        )
        outputs.append(
            _label(
                scenario,
                "injected_reduced_activity",
                f"reduced_{severity}",
                severity,
                (0, 0, 1, 0),
                duration,
            )
        )

    # Exit-door cases are independent from nocturnal transitions except for the
    # severe scenario, which represents a night opening after inactivity.
    exit_settings = {
        "mild": (0.90, 1.05, 0, 1),
        "moderate": (0.95, 1.35, 0, 2),
        "severe": (0.99, 1.65, 2, 3),
    }
    for severity, (quantile, multiplier, night_openings, duration) in exit_settings.items():
        scenario = ordered.copy()
        scenario["entrance_activity"] = np.maximum(
            scenario["entrance_activity"],
            _quantile(baseline, "entrance_activity", quantile) * multiplier,
        )
        scenario["night_entrance_activity"] = np.maximum(
            scenario["night_entrance_activity"], night_openings
        )
        if severity == "severe":
            scenario["longest_daily_inactivity"] = np.maximum(
                scenario["longest_daily_inactivity"],
                _quantile(baseline, "longest_daily_inactivity", 0.95) * 1.20,
            )
        outputs.append(
            _label(
                scenario,
                "injected_exit_door",
                f"exit_{severity}",
                severity,
                (0, 0, 0, 1),
                duration,
            )
        )

    # Hard negatives resemble one part of a positive rule but should not alert.
    hard_negatives: list[tuple[str, pd.DataFrame]] = []

    late_breakfast = ordered.copy()
    late_breakfast["meal_time_variability"] = (
        late_breakfast["meal_time_variability"].fillna(0) + 60
    )
    hard_negatives.append(("late_breakfast", late_breakfast))

    short_kitchen = ordered.copy()
    short_kitchen["kitchen_total_duration"] *= 0.75
    short_kitchen["meal_session_count"] += 1
    hard_negatives.append(("short_kitchen_visit", short_kitchen))

    eating_outside = ordered.copy()
    eating_outside["probable_lunch"] = 0
    eating_outside["missing_usual_meal_window"] = 1
    hard_negatives.append(("eating_outside", eating_outside))

    isolated_missed = ordered.copy()
    isolated_missed["probable_breakfast"] = 0
    isolated_missed["missing_usual_meal_window"] = 1
    isolated_missed["kitchen_total_duration"] *= 0.65
    hard_negatives.append(("isolated_missed_window", isolated_missed))

    weekend = ordered.copy()
    weekend["meal_time_variability"] = weekend["meal_time_variability"].fillna(0) + 35
    weekend["evening_transitions"] *= 1.15
    hard_negatives.append(("normal_weekend_shift", weekend))

    daytime_exit = ordered.copy()
    daytime_exit["entrance_activity"] = np.maximum(
        daytime_exit["entrance_activity"],
        _quantile(baseline, "entrance_activity", 0.85),
    )
    daytime_exit["night_entrance_activity"] = 0
    hard_negatives.append(("normal_daytime_exit", daytime_exit))

    bathroom = ordered.copy()
    bathroom["night_active_minutes"] *= 1.10
    bathroom["night_transitions"] += 2
    bathroom["night_entrance_activity"] = 0
    bathroom["night_only_bathroom_trip"] = 1
    hard_negatives.append(("normal_night_bathroom", bathroom))

    for scenario_name, scenario in hard_negatives:
        outputs.append(
            _label(
                scenario,
                "hard_negative",
                scenario_name,
                "none",
                (0, 0, 0, 0),
                1,
            )
        )

    controlled = pd.concat(outputs, ignore_index=True)
    controlled["group_id"] = (
        controlled["resident"].astype(str)
        + "_"
        + controlled["date"].dt.strftime("%Y%m%d")
    )
    controlled["scenario_id"] = (
        controlled["group_id"] + "_" + controlled["scenario"]
    )
    controlled["baseline_days"] = baseline_days
    return controlled.sort_values(["date", "scenario"]).reset_index(drop=True)
