"""Tests for temporal splitting and leakage guards."""

import pandas as pd

from digital_guardian.evaluation import (
    assert_leakage_safe_features,
    expanding_window_splits,
)


def test_temporal_split_has_strict_time_order() -> None:
    dates = pd.Series(pd.date_range("2024-01-01", periods=100))
    folds = [
        {"train_end_day": 60, "test_start_day": 61, "test_end_day": 90}
    ]
    train, test, _ = expanding_window_splits(dates, folds)[0]
    assert dates.iloc[train].max() < dates.iloc[test].min()


def test_target_cannot_appear_in_features() -> None:
    try:
        assert_leakage_safe_features(
            ["night_transitions", "meal_routine_disruption"],
            ["meal_routine_disruption"],
        )
    except ValueError:
        return
    raise AssertionError("Expected target leakage to be rejected")


def test_future_feature_name_is_rejected() -> None:
    try:
        assert_leakage_safe_features(["future_7_day_mean"], [])
    except ValueError:
        return
    raise AssertionError("Expected future-looking feature to be rejected")
