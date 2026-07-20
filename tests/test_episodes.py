"""Tests for room episode and transition inference."""

import pandas as pd

from digital_guardian.episodes import build_room_episodes, build_transitions


def events() -> pd.DataFrame:
    times = pd.to_datetime(
        [
            "2024-01-01 08:00:00",
            "2024-01-01 08:01:00",
            "2024-01-01 08:02:00",
            "2024-01-01 08:03:00",
            "2024-01-01 08:10:00",
        ]
    )
    return pd.DataFrame(
        {
            "resident": "aruba",
            "source_row": range(5),
            "timestamp": times,
            "sensor": ["Bedroom", "Bedroom", "Hall", "Hall", "Hall"],
            "state": ["ON"] * 5,
        }
    )


def test_repeated_triggers_form_one_episode() -> None:
    episodes = build_room_episodes(events(), gap_minutes=5)
    assert episodes["room"].tolist() == ["Bedroom", "Hall", "Hall"]
    assert episodes["event_count"].tolist() == [2, 2, 1]
    assert episodes.iloc[0]["duration_minutes"] == 1


def test_only_room_changes_form_transitions() -> None:
    transitions = build_transitions(build_room_episodes(events(), gap_minutes=5))
    assert len(transitions) == 1
    assert transitions.iloc[0]["from_room"] == "Bedroom"
    assert transitions.iloc[0]["to_room"] == "Hall"


def test_gap_threshold_must_be_positive() -> None:
    try:
        build_room_episodes(events(), gap_minutes=0)
    except ValueError:
        return
    raise AssertionError("Expected a ValueError")
