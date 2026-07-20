"""Tests for baseline-relative operational labels."""

import pandas as pd

from digital_guardian.labels import build_operational_labels


def daily_fixture() -> pd.DataFrame:
    days = 70
    frame = pd.DataFrame(
        {
            "resident": ["r"] * days,
            "date": pd.date_range("2024-01-01", periods=days),
            "night_active_minutes": [10.0] * days,
            "night_transitions": [5.0] * days,
            "night_activity_span": [30.0] * days,
            "night_entrance_activity": [0] * days,
            "night_only_bathroom_trip": [0] * days,
            "total_active_minutes": [100.0] * days,
            "longest_daily_inactivity": [300.0] * days,
            "missing_usual_meal_window": [0] * days,
            "probable_breakfast": [1] * days,
            "probable_lunch": [1] * days,
            "probable_dinner": [1] * days,
            "kitchen_total_duration": [30.0] * days,
            "entrance_activity": [2.0] * days,
        }
    )
    return frame


def test_baseline_days_are_never_operationally_labelled() -> None:
    labelled, _ = build_operational_labels(daily_fixture(), baseline_days=60)
    assert labelled.iloc[:60]["operational_label"].eq("Baseline calibration").all()


def test_short_bathroom_trip_excludes_nocturnal_disruption() -> None:
    frame = daily_fixture()
    frame.loc[65, [
        "night_active_minutes", "night_transitions", "night_activity_span",
        "night_entrance_activity", "night_only_bathroom_trip",
    ]] = [100, 50, 300, 1, 1]
    labelled, _ = build_operational_labels(frame, baseline_days=60)
    assert not labelled.loc[65, "nocturnal_routine_disruption"]


def test_meal_disruption_requires_two_of_three_days() -> None:
    frame = daily_fixture()
    frame.loc[[62, 64], "missing_usual_meal_window"] = 1
    frame.loc[[62, 64], "probable_breakfast"] = 0
    frame.loc[[62, 64], "kitchen_total_duration"] = 0
    labelled, _ = build_operational_labels(frame, baseline_days=60)
    assert not labelled.loc[62, "meal_routine_disruption"]
    assert labelled.loc[64, "meal_routine_disruption"]
