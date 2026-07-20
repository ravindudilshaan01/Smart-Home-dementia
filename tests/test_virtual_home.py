import pandas as pd

from digital_guardian.virtual_home import (
    SCENARIOS,
    movement_to_events,
    sensor_detects,
)


def test_stationary_resident_generates_retriggers_not_new_visits():
    _, events = movement_to_events(
        [("08:00", 2, 8), ("08:10", 2, 8)], pd.Timestamp("2026-01-01")
    )
    bedroom = events.loc[events["sensor_id"].eq("PIR_BEDROOM")]
    assert bedroom["state"].eq("ON").sum() >= 2
    assert not bedroom["state"].eq("OFF").any()


def test_night_entrance_path_generates_door_events():
    _, events = movement_to_events(
        SCENARIOS["Night-time entrance activity"], pd.Timestamp("2026-01-01")
    )
    door = events.loc[events["sensor_id"].eq("DOOR_ENTRANCE")]
    assert {"OPEN", "CLOSE"} <= set(door["state"])


def test_sensor_radius():
    assert sensor_detects((2, 8, 2.5, "Bedroom"), 2, 8)
    assert not sensor_detects((2, 8, 1.0, "Bedroom"), 9, 1)
