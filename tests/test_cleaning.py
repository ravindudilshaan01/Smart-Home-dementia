"""Tests for event-cleaning semantics."""

import pandas as pd

from digital_guardian.cleaning import (
    clean_events,
    impossible_state_mask,
    normalize_events,
    repeated_on_mask,
)


def sample_events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "resident": ["aruba"] * 5,
            "source_row": range(5),
            "date": ["2024-01-01"] * 5,
            "time": ["01:00:02", "01:00:01", "01:00:03", "01:00:04", "01:00:04"],
            "sensor": [" Kitchen ", "Kitchen", "OutsideDoor", "Kitchen", "Kitchen"],
            "state": ["on", "ON", "BROKEN", "OFF", "OFF"],
        }
    )


def test_state_validation_uses_known_aggregated_vocabulary() -> None:
    events = sample_events()
    assert impossible_state_mask(events.assign(sensor=events.sensor.str.strip(), state=events.state.str.upper())).tolist() == [
        False, False, True, False, False
    ]


def test_cleaning_sorts_deduplicates_and_removes_impossible_states() -> None:
    cleaned = clean_events(sample_events())
    assert cleaned["timestamp"].is_monotonic_increasing
    assert len(cleaned) == 3
    assert set(cleaned["sensor"]) == {"Kitchen"}


def test_repeated_on_is_measured_after_chronological_ordering() -> None:
    events = normalize_events(sample_events().iloc[:2].copy())
    assert repeated_on_mask(events).sum() == 1
