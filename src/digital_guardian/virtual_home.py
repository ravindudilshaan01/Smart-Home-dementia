"""Top-down virtual home that generates sensor events from resident movement."""

from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from digital_guardian.config import PERSISTENCE_CONFIGS
from digital_guardian.episodes import build_room_episodes, build_transitions
from digital_guardian.features import build_daily_feature_table
from digital_guardian.models import ANOMALY_FEATURES, score_anomalies
from digital_guardian.persistence import add_persistence_features, temporal_status

ROOMS = {
    "Bedroom": (0, 4, 5, 10),
    "Bathroom": (4, 7, 5, 10),
    "Hall": (7, 10, 5, 10),
    "LivingRoom": (0, 5, 0, 5),
    "Kitchen": (5, 10, 0, 5),
    "OutsideDoor": (4, 6, -1.5, 0),
    "Study": (10, 12.5, 5, 10),
    "Laundry": (12.5, 15, 5, 10),
    "DiningRoom": (10, 12.5, 0, 5),
    "Utility": (12.5, 15, 0, 5),
    "Office": (15, 18, 0, 5),
}
SENSORS = {
    "PIR_BEDROOM": (2, 8, 2.2, "Bedroom"),
    "PIR_BATHROOM": (5.5, 7.5, 1.6, "Bathroom"),
    "PIR_HALL": (8.5, 7.5, 1.6, "Hall"),
    "PIR_LIVING": (2.5, 2.5, 2.4, "LivingRoom"),
    "PIR_KITCHEN": (7.5, 2.5, 2.4, "Kitchen"),
    "PIR_ENTRANCE": (5, -0.5, 1.2, "OutsideDoor"),
    "PIR_STUDY": (11.25, 7.5, 1.2, "Study"),
    "PIR_LAUNDRY": (13.75, 7.5, 1.2, "Laundry"),
    "PIR_DINING": (11.25, 2.5, 1.2, "DiningRoom"),
    "PIR_UTILITY": (13.75, 2.5, 1.2, "Utility"),
    "PIR_OFFICE": (16.5, 2.5, 1.3, "Office"),
}
MODEL_FILES = {
    "nocturnal": "nocturnal_model.joblib",
    "reduced_activity": "reduced_activity_model.joblib",
    "meal": "meal_model.joblib",
    "exit_door": "exit_door_model.joblib",
}
PROBABILITY_COLUMNS = {
    "nocturnal": "nocturnal_probability",
    "reduced_activity": "reduced_activity_probability",
    "meal": "meal_probability",
    "exit_door": "exit_door_probability",
}

NORMAL = [
    ("06:30", 2, 8), ("06:40", 5.5, 7.5), ("06:50", 2, 8),
    ("07:30", 7.5, 2.5), ("08:00", 2.5, 2.5), ("12:30", 7.5, 2.5),
    ("13:00", 2.5, 2.5), ("18:30", 7.5, 2.5), ("20:00", 2.5, 2.5),
    ("22:30", 2, 8),
]
SCENARIOS = {
    "Normal daily routine": NORMAL,
    "Normal night bathroom visit": NORMAL + [
        ("23:50", 2, 8), ("23:56", 5.5, 7.5), ("23:59", 2, 8)
    ],
    "One unusual night": NORMAL + [
        ("23:05", 8.5, 7.5), ("23:11", 2.5, 2.5),
        ("23:17", 7.5, 2.5), ("23:23", 5.5, 7.5),
        ("23:29", 11.25, 7.5), ("23:35", 13.75, 7.5),
        ("23:41", 11.25, 2.5), ("23:47", 13.75, 2.5),
        ("23:53", 16.5, 2.5), ("00:15", 7.5, 2.5),
        ("00:35", 11.25, 7.5),
        ("00:55", 13.75, 7.5), ("01:15", 11.25, 2.5),
        ("01:35", 13.75, 2.5), ("01:55", 16.5, 2.5),
        ("02:15", 8.5, 7.5), ("02:45", 2.5, 2.5),
        ("03:15", 7.5, 2.5), ("03:35", 11.25, 7.5),
        ("03:55", 13.75, 7.5), ("04:15", 11.25, 2.5),
        ("04:35", 13.75, 2.5), ("04:55", 16.5, 2.5),
        ("05:30", 2, 8), ("10:05", 2, 8),
    ],
    "Reduced activity": [
        ("08:00", 2, 8), ("10:00", 2.5, 2.5), ("18:00", 2, 8), ("22:30", 2, 8)
    ],
    "Meal-routine disruption": [
        point for point in NORMAL if point[1:3] != (7.5, 2.5)
    ],
    "Night-time entrance activity": NORMAL + [
        ("23:25", 8.5, 7.5), ("23:35", 5, -0.8), ("23:45", 8.5, 7.5)
    ],
}
DEMO_SEQUENCE = [
    "Normal daily routine", "One unusual night", "Normal daily routine",
    "One unusual night", "One unusual night",
]


def interpolate_path(path: list[tuple[str, float, float]], steps: int = 8) -> list[dict]:
    frames: list[dict] = []
    timed_points = []
    prior = None
    offset = 0
    for time_text, x, y in path:
        timestamp = pd.Timestamp(f"2026-01-01 {time_text}") + pd.Timedelta(days=offset)
        if prior is not None and timestamp < prior:
            offset += 1
            timestamp += pd.Timedelta(days=1)
        timed_points.append((timestamp, x, y))
        prior = timestamp
    for index, (timestamp, x, y) in enumerate(timed_points):
        if index == len(path) - 1:
            frames.append({"timestamp": timestamp, "x": x, "y": y})
            continue
        end, next_x, next_y = timed_points[index + 1]
        interval = end - timestamp
        movement_duration = min(interval, pd.Timedelta(minutes=2))
        movement_start = end - movement_duration
        for held_at in pd.date_range(timestamp, movement_start, freq="2min"):
            frames.append({"timestamp": held_at, "x": x, "y": y})
        for fraction in np.linspace(0, 1, steps, endpoint=False):
            frames.append({
                "timestamp": movement_start + movement_duration * fraction,
                "x": x + (next_x - x) * fraction,
                "y": y + (next_y - y) * fraction,
            })
    return sorted(frames, key=lambda item: item["timestamp"])


def sensor_detects(sensor: tuple[float, float, float, str], x: float, y: float) -> bool:
    sensor_x, sensor_y, radius, _ = sensor
    return math.hypot(x - sensor_x, y - sensor_y) <= radius


def movement_to_events(
    path: list[tuple[str, float, float]], day: pd.Timestamp, resident: str = "simulated"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = pd.DataFrame(interpolate_path(path))
    frames["timestamp"] = day.normalize() + (
        frames["timestamp"] - pd.Timestamp("2026-01-01")
    )
    states = {sensor: False for sensor in SENSORS}
    last_on = {sensor: None for sensor in SENSORS}
    events = []
    prior_y = None
    for frame in frames.itertuples(index=False):
        for sensor_id, sensor in SENSORS.items():
            active = sensor_detects(sensor, frame.x, frame.y)
            retrigger = (
                active and states[sensor_id]
                and last_on[sensor_id] is not None
                and frame.timestamp - last_on[sensor_id] >= pd.Timedelta(minutes=2)
            )
            if active != states[sensor_id] or retrigger:
                events.append({
                    "resident": resident, "timestamp": frame.timestamp,
                    "sensor_id": sensor_id, "sensor": sensor[3],
                    "state": "ON" if active else "OFF", "event_type": "PIR",
                })
                if active:
                    last_on[sensor_id] = frame.timestamp
                states[sensor_id] = active
                if sensor_id == "PIR_KITCHEN" and active != states.get("_stove", False):
                    events.append({
                        "resident": resident, "timestamp": frame.timestamp,
                        "sensor_id": "STOVE_KITCHEN", "sensor": "Kitchen",
                        "state": "ON" if active else "OFF", "event_type": "STOVE",
                    })
                    states["_stove"] = active
        if prior_y is not None and (prior_y >= 0 > frame.y or prior_y < 0 <= frame.y):
            events.extend([
                {"resident": resident, "timestamp": frame.timestamp, "sensor_id": "DOOR_ENTRANCE",
                 "sensor": "OutsideDoor", "state": "OPEN", "event_type": "DOOR"},
                {"resident": resident, "timestamp": frame.timestamp + pd.Timedelta(seconds=10),
                 "sensor_id": "DOOR_ENTRANCE", "sensor": "OutsideDoor",
                 "state": "CLOSE", "event_type": "DOOR"},
            ])
        prior_y = frame.y
    events = pd.DataFrame(events).sort_values("timestamp").reset_index(drop=True)
    events["source_row"] = np.arange(len(events))
    frames["day"] = day.normalize()
    return frames, events


def simulate_sequence(names: list[str], start: str = "2026-01-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    frame_parts, event_parts = [], []
    for offset, name in enumerate(names):
        day = pd.Timestamp(start) + pd.Timedelta(days=offset)
        frames, events = movement_to_events(SCENARIOS[name], day)
        frames["scenario"] = name
        frames["day_number"] = offset + 1
        events["scenario"] = name
        events["simulation_date"] = day.normalize()
        event_parts.append(events)
        frame_parts.append(frames)
    events = pd.concat(event_parts, ignore_index=True).sort_values("timestamp")
    events["source_row"] = np.arange(len(events))
    return pd.concat(frame_parts, ignore_index=True), events.reset_index(drop=True)


def events_to_predictions(events: pd.DataFrame, models_dir: str | Path = "artifacts/models") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run generated events through episodes, features, saved models, and persistence."""
    episodes = build_room_episodes(events, gap_minutes=5)
    transitions = build_transitions(episodes)
    features = build_daily_feature_table(episodes, transitions)
    dates = (
        pd.DatetimeIndex(events["simulation_date"].drop_duplicates().sort_values())
        if "simulation_date" in events
        else pd.date_range(events["timestamp"].min().normalize(), events["timestamp"].max().normalize())
    )
    features = pd.DataFrame({"resident": "simulated", "date": dates}).merge(
        features, how="left", on=["resident", "date"]
    )
    schema = __import__("json").loads(
        (Path(models_dir) / "feature_schema.json").read_text(encoding="utf-8")
    )
    feature_names = [item["name"] for item in schema["features"]]
    for column in set(feature_names + ANOMALY_FEATURES):
        if column not in features:
            features[column] = np.nan
    output = features[["resident", "date"]].rename(columns={"resident": "resident_id"})
    anomaly_bundle = joblib.load(Path(models_dir) / "aruba_personal_anomaly_models.joblib")
    output["anomaly_score"] = score_anomalies(anomaly_bundle, features)[
        "isolation_forest_anomaly_score"
    ].to_numpy()
    for target, model_file in MODEL_FILES.items():
        model = joblib.load(Path(models_dir) / model_file)
        probability = PROBABILITY_COLUMNS[target]
        output[probability] = model.predict_proba(features[feature_names])[:, 1]
        output = add_persistence_features(
            output, probability_column=probability, config=PERSISTENCE_CONFIGS[target]
        )
    night_exit = features["night_entrance_activity"].fillna(0).gt(0)
    output["severe_night_exit"] = night_exit.to_numpy()
    output["exit_door_temporal_status"] = [
        temporal_status(
            daily_probability=float(row.exit_door_probability),
            persistence_level=str(row.exit_door_persistence_level),
            severe_safety_event=bool(row.severe_night_exit),
        )["status"]
        for row in output.itertuples()
    ]
    return features, output
