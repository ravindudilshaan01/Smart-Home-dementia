"""Construct room occupancy episodes from cleaned sensor events."""

from __future__ import annotations

import numpy as np
import pandas as pd

ACTIVE_STATES = frozenset({"ON", "OPEN"})
DEFAULT_GAP_MINUTES = 5


def build_room_episodes(
    events: pd.DataFrame,
    gap_minutes: int = DEFAULT_GAP_MINUTES,
) -> pd.DataFrame:
    """Collapse consecutive same-room triggers into occupancy episodes.

    A room change is always an episode boundary. Consecutive events in the
    same room remain in one episode when their gap does not exceed the chosen
    threshold. Only active states contribute to occupancy inference.
    """
    if gap_minutes <= 0:
        raise ValueError("gap_minutes must be positive")
    required = {"resident", "timestamp", "sensor", "state"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Missing event columns: {sorted(missing)}")

    active = events.loc[events["state"].isin(ACTIVE_STATES)].copy()
    active = active.dropna(subset=["resident", "timestamp", "sensor"])
    active = active.sort_values(
        ["resident", "timestamp", "source_row"]
        if "source_row" in active else ["resident", "timestamp"],
        kind="stable",
    )
    if active.empty:
        return pd.DataFrame(
            columns=[
                "resident", "episode_id", "room", "start_time", "end_time",
                "duration_minutes", "event_count",
            ]
        )

    prior_resident = active["resident"].shift()
    prior_room = active["sensor"].shift()
    gap = active["timestamp"].sub(active["timestamp"].shift())
    new_episode = (
        active["resident"].ne(prior_resident)
        | active["sensor"].ne(prior_room)
        | gap.gt(pd.Timedelta(minutes=gap_minutes))
        | gap.isna()
    )
    active["episode_id"] = new_episode.groupby(active["resident"]).cumsum().astype(int)

    episodes = (
        active.groupby(["resident", "episode_id"], sort=False)
        .agg(
            room=("sensor", "first"),
            start_time=("timestamp", "min"),
            end_time=("timestamp", "max"),
            event_count=("timestamp", "size"),
        )
        .reset_index()
    )
    episodes["duration_minutes"] = (
        episodes["end_time"] - episodes["start_time"]
    ).dt.total_seconds().div(60).clip(lower=0)
    return episodes


def compare_gap_thresholds(
    events: pd.DataFrame, thresholds: tuple[int, ...] = (2, 5, 10)
) -> pd.DataFrame:
    """Summarize episode sensitivity for candidate gap thresholds."""
    rows = []
    active_count = int(events["state"].isin(ACTIVE_STATES).sum())
    days = max(events["timestamp"].dt.date.nunique(), 1)
    for threshold in thresholds:
        episodes = build_room_episodes(events, threshold)
        rows.append(
            {
                "gap_minutes": threshold,
                "episode_count": len(episodes),
                "episodes_per_day": len(episodes) / days,
                "events_collapsed_fraction": (
                    1 - len(episodes) / active_count if active_count else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def build_transitions(episodes: pd.DataFrame) -> pd.DataFrame:
    """Create transitions only when the inferred room changes."""
    ordered = episodes.sort_values(["resident", "start_time"], kind="stable").copy()
    ordered["from_room"] = ordered.groupby("resident")["room"].shift()
    transitions = ordered.loc[
        ordered["from_room"].notna() & ordered["room"].ne(ordered["from_room"])
    ].copy()
    return transitions.rename(
        columns={"room": "to_room", "start_time": "transition_time"}
    )[
        ["resident", "transition_time", "from_room", "to_room"]
    ].reset_index(drop=True)
