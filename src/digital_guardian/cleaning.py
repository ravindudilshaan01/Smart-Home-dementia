"""Validate and clean timestamps, sensor identifiers, and sensor states."""

from __future__ import annotations

import pandas as pd

DOOR_STATES = frozenset({"OPEN", "CLOSE"})
MOTION_STATES = frozenset({"ON", "OFF"})
VALID_STATES = MOTION_STATES | DOOR_STATES


def normalize_events(events: pd.DataFrame) -> pd.DataFrame:
    """Normalize text fields and create a timestamp without hiding bad rows."""
    cleaned = events.copy()
    cleaned["sensor"] = cleaned["sensor"].astype("string").str.strip()
    cleaned["state"] = cleaned["state"].astype("string").str.strip().str.upper()
    if "activity_label" in cleaned:
        cleaned["activity_label"] = (
            cleaned["activity_label"].astype("string").str.strip()
        )
        cleaned["activity_label"] = cleaned["activity_label"].replace("", pd.NA)

    combined = cleaned["date"].astype("string") + " " + cleaned["time"].astype("string")
    cleaned["timestamp"] = pd.to_datetime(combined, format="mixed", errors="coerce")
    return cleaned


def allowed_states(sensor: str) -> frozenset[str]:
    """Return valid states for the room-aggregated Kaggle derivative.

    Room labels can combine motion and contact devices. For example,
    ``OutsideDoor`` has ON/OFF and OPEN/CLOSE in Aruba, and Milan's Kitchen
    also contains contact states. Physical sensor-specific validation is not
    possible after this aggregation.
    """
    del sensor
    return VALID_STATES


def impossible_state_mask(events: pd.DataFrame) -> pd.Series:
    """Identify state values incompatible with the sensor type."""
    return pd.Series(
        [
            pd.isna(sensor) or pd.isna(state) or state not in allowed_states(sensor)
            for sensor, state in zip(events["sensor"], events["state"])
        ],
        index=events.index,
        dtype=bool,
    )


def repeated_on_mask(events: pd.DataFrame) -> pd.Series:
    """Mark ON events immediately preceded by ON for the same resident/sensor."""
    ordered = events.sort_values(["resident", "sensor", "timestamp", "source_row"])
    previous = ordered.groupby(["resident", "sensor"], dropna=False)["state"].shift()
    marked = ordered["state"].eq("ON") & previous.eq("ON")
    return marked.reindex(events.index, fill_value=False)


def clean_events(events: pd.DataFrame) -> pd.DataFrame:
    """Return valid, deduplicated events in chronological order.

    Repeated ON events are retained because they may represent sensor
    retriggering; the audit reports them separately.
    """
    cleaned = normalize_events(events)
    cleaned = cleaned.dropna(subset=["timestamp", "sensor", "state"])
    cleaned = cleaned.loc[~impossible_state_mask(cleaned)]
    duplicate_subset = ["resident", "timestamp", "sensor", "state"]
    if "activity_label" in cleaned:
        duplicate_subset.append("activity_label")
    cleaned = cleaned.drop_duplicates(subset=duplicate_subset, keep="first")
    return cleaned.sort_values(
        ["resident", "timestamp", "source_row"], kind="stable"
    ).reset_index(drop=True)
