"""Tests for repaired behavioural feature semantics."""

import numpy as np
import pandas as pd

from digital_guardian.features import (
    add_longitudinal_features,
    count_probable_meal_windows,
    meal_session_features,
    transition_features,
)


def episode_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "resident": ["r"] * 4,
            "episode_id": [1, 2, 3, 4],
            "room": ["Bedroom", "Hall", "Kitchen", "Kitchen"],
            "start_time": pd.to_datetime(
                [
                    "2024-01-01 07:00",
                    "2024-01-01 07:10",
                    "2024-01-01 07:30",
                    "2024-01-01 12:30",
                ]
            ),
            "end_time": pd.to_datetime(
                [
                    "2024-01-01 07:05",
                    "2024-01-01 07:11",
                    "2024-01-01 07:38",
                    "2024-01-01 12:40",
                ]
            ),
            "duration_minutes": [5.0, 1.0, 8.0, 10.0],
            "event_count": [3, 2, 5, 6],
        }
    )


def test_meal_sessions_are_integer_proxies_not_booleans() -> None:
    features = meal_session_features(episode_frame())
    assert features.iloc[0]["meal_session_count"] == 2
    assert features.iloc[0]["probable_breakfast"] == 1
    assert features.iloc[0]["probable_lunch"] == 1
    assert np.issubdtype(features["meal_session_count"].dtype, np.integer)


def test_meals_detected_is_integer() -> None:
    result = count_probable_meal_windows(True, False, True)
    assert isinstance(result, int)
    assert 0 <= result <= 3


def test_transition_features_ignore_repeated_rooms() -> None:
    episodes = episode_frame()
    transitions = pd.DataFrame(
        {
            "resident": ["r", "r"],
            "transition_time": pd.to_datetime(
                ["2024-01-01 07:10", "2024-01-01 07:30"]
            ),
            "from_room": ["Bedroom", "Hall"],
            "to_room": ["Hall", "Kitchen"],
        }
    )
    result = transition_features(episodes, transitions)
    assert result.iloc[0]["total_transitions"] == 2
    assert result.iloc[0]["unique_rooms"] == 3


def test_longitudinal_features_use_prior_days_only() -> None:
    daily = pd.DataFrame(
        {
            "resident": ["r"] * 10,
            "date": pd.date_range("2024-01-01", periods=10),
            "night_transitions": range(10),
        }
    )
    result = add_longitudinal_features(daily, ["night_transitions"])
    assert np.isnan(result.loc[0, "night_transitions_rolling_7_day_mean"])
    assert result.loc[3, "night_transitions_rolling_7_day_mean"] == 1
