"""Create reproducible routine and safety-related behavioural features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _clock_minutes(timestamp: pd.Series) -> pd.Series:
    return timestamp.dt.hour * 60 + timestamp.dt.minute + timestamp.dt.second / 60


def count_probable_meal_windows(
    probable_breakfast: object,
    probable_lunch: object,
    probable_dinner: object,
) -> int:
    """Return a Python integer from zero to three probable meal windows."""
    return int(
        bool(probable_breakfast)
        + bool(probable_lunch)
        + bool(probable_dinner)
    )


def room_episode_features(episodes: pd.DataFrame) -> pd.DataFrame:
    """Aggregate visit and dwell statistics for every resident/day/room."""
    frame = episodes.copy()
    frame["date"] = frame["start_time"].dt.normalize()
    grouped = frame.groupby(["resident", "date", "room"])
    room = grouped.agg(
        visit_count=("episode_id", "size"),
        total_dwell_minutes=("duration_minutes", "sum"),
        average_dwell_minutes=("duration_minutes", "mean"),
        longest_dwell_minutes=("duration_minutes", "max"),
        first_visit=("start_time", "min"),
        last_visit=("end_time", "max"),
    )
    wide = room.unstack("room")
    wide.columns = [
        f"{str(room_name).lower()}_{metric}"
        for metric, room_name in wide.columns
    ]
    return wide.reset_index()


def _entropy(values: pd.Series) -> float:
    probabilities = values.value_counts(normalize=True)
    return float(-(probabilities * np.log2(probabilities)).sum())


def transition_features(
    episodes: pd.DataFrame, transitions: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate daily room changes and their directional entropy."""
    episode_days = episodes.assign(date=episodes["start_time"].dt.normalize())
    base = episode_days.groupby(["resident", "date"]).agg(
        unique_rooms=("room", "nunique"),
        total_active_minutes=("duration_minutes", "sum"),
        entrance_activity=(
            "room",
            lambda rooms: rooms.str.casefold().eq("outsidedoor").sum(),
        ),
    ).reset_index()

    context_rows = []
    for (resident, date), day in episode_days.groupby(["resident", "date"]):
        day = day.sort_values("start_time")
        day_start = pd.Timestamp(date)
        day_end = day_start + pd.Timedelta(days=1)
        gap_starts = [day_start, *day["end_time"].tolist()]
        gap_ends = [*day["start_time"].tolist(), day_end]
        longest_gap = max(
            (
                right - left
                for left, right in zip(gap_starts, gap_ends)
                if right >= left
            ),
            default=pd.Timedelta(0),
        )
        hour = day["start_time"].dt.hour
        night = day.loc[(hour >= 22) | (hour < 6)]
        night_rooms = night["room"].str.casefold().tolist()
        early = night.loc[night["start_time"].dt.hour < 6]
        late = night.loc[night["start_time"].dt.hour >= 22]
        segment_spans = [
            (segment["end_time"].max() - segment["start_time"].min()).total_seconds()
            / 60
            for segment in (early, late)
            if not segment.empty
        ]
        night_span = max(segment_spans, default=0)
        context_rows.append(
            {
                "resident": resident,
                "date": date,
                "longest_daily_inactivity": longest_gap.total_seconds() / 60,
                "night_activity_span": night_span,
                "night_entrance_activity": sum(
                    room == "outsidedoor" for room in night_rooms
                ),
                "night_only_bathroom_trip": int(
                    night_rooms == ["bedroom", "bathroom", "bedroom"]
                ),
            }
        )
    base = base.merge(
        pd.DataFrame(context_rows), how="left", on=["resident", "date"]
    )
    if transitions.empty:
        for column in (
            "total_transitions", "night_transitions", "evening_transitions",
            "transition_entropy",
        ):
            base[column] = 0
        return base

    frame = transitions.copy()
    frame["date"] = frame["transition_time"].dt.normalize()
    hour = frame["transition_time"].dt.hour
    frame["night"] = (hour >= 22) | (hour < 6)
    frame["evening"] = (hour >= 18) & (hour < 22)
    frame["edge"] = frame["from_room"] + "→" + frame["to_room"]
    daily = frame.groupby(["resident", "date"]).agg(
        total_transitions=("edge", "size"),
        night_transitions=("night", "sum"),
        evening_transitions=("evening", "sum"),
        transition_entropy=("edge", _entropy),
    )
    return base.merge(daily.reset_index(), how="left", on=["resident", "date"]).fillna(
        {
            "total_transitions": 0,
            "night_transitions": 0,
            "evening_transitions": 0,
            "transition_entropy": 0,
        }
    )


def sleep_features(episodes: pd.DataFrame) -> pd.DataFrame:
    """Estimate overnight rest from the longest inactivity between 18:00–10:00.

    Each output date denotes the evening on which the overnight window begins.
    Night interruption and bedroom-exit measures remain sensor-pattern proxies,
    not confirmed sleep or wandering events.
    """
    rows: list[dict[str, object]] = []
    for resident, resident_episodes in episodes.groupby("resident"):
        first_date = resident_episodes["start_time"].min().normalize()
        max_timestamp = resident_episodes["end_time"].max()
        last_date = (max_timestamp - pd.Timedelta(days=1, hours=10)).normalize()
        if last_date < first_date:
            continue
        for date in pd.date_range(first_date, last_date, freq="D"):
            start = date + pd.Timedelta(hours=18)
            end = date + pd.Timedelta(days=1, hours=10)
            window = resident_episodes.loc[
                resident_episodes["start_time"].between(start, end)
            ].sort_values("start_time")

            boundaries = [start, *window["end_time"].tolist(), end]
            next_starts = [*window["start_time"].tolist(), end]
            gaps = [
                (right - left, left, right)
                for left, right in zip(boundaries, next_starts)
                if right >= left
            ]
            longest, sleep_start, wake = max(gaps, key=lambda item: item[0])
            nocturnal = window.loc[
                (window["start_time"].dt.hour >= 22)
                | (window["start_time"].dt.hour < 6)
            ]
            room_change = nocturnal["room"].ne(nocturnal["room"].shift())
            interruptions = int((room_change & nocturnal["room"].ne("Bedroom")).sum())
            bedroom_exit = (
                nocturnal["room"].shift().eq("Bedroom")
                & nocturnal["room"].ne("Bedroom")
            )
            rows.append(
                {
                    "resident": resident,
                    "date": date,
                    "estimated_sleep_start": sleep_start,
                    "estimated_wake_time": wake,
                    "estimated_sleep_duration": longest.total_seconds() / 3600,
                    "night_interruptions": interruptions,
                    "night_active_minutes": nocturnal["duration_minutes"].sum(),
                    "night_bedroom_exits": int(bedroom_exit.sum()),
                    "longest_overnight_inactivity": longest.total_seconds() / 60,
                    "sleep_midpoint": sleep_start + longest / 2,
                }
            )
    result = pd.DataFrame(rows)
    if result.empty:
        return pd.DataFrame(columns=[
            "resident", "date", "estimated_sleep_start", "estimated_wake_time",
            "estimated_sleep_duration", "night_interruptions",
            "night_active_minutes", "night_bedroom_exits",
            "longest_overnight_inactivity", "sleep_midpoint",
            "wake_time_variability",
        ])
    result["wake_clock_minutes"] = _clock_minutes(result["estimated_wake_time"])
    result["wake_time_variability"] = result.groupby("resident")[
        "wake_clock_minutes"
    ].transform(lambda values: values.rolling(7, min_periods=3).std())
    return result.drop(columns="wake_clock_minutes")


def meal_session_features(
    episodes: pd.DataFrame,
    minimum_duration_minutes: float = 5,
    minimum_event_count: int = 3,
    baseline_days: int = 30,
) -> pd.DataFrame:
    """Detect probable kitchen sessions in personal meal windows.

    Meal windows are calibrated per resident from the first ``baseline_days``
    using qualifying kitchen episodes in broad breakfast (05–11), lunch
    (11–16), and dinner (16–22) periods. Later sessions must fall within
    90 minutes of that fixed median. These are probable sessions, not evidence
    that a meal was eaten.
    """
    frame = episodes.loc[
        episodes["room"].str.casefold().eq("kitchen")
        & episodes["duration_minutes"].ge(minimum_duration_minutes)
        & episodes["event_count"].ge(minimum_event_count)
    ].copy()
    frame["date"] = frame["start_time"].dt.normalize()
    frame["clock_minutes"] = _clock_minutes(frame["start_time"])
    broad = {
        "breakfast": (5 * 60, 11 * 60),
        "lunch": (11 * 60, 16 * 60),
        "dinner": (16 * 60, 22 * 60),
    }
    candidates = []
    for name, (lower, upper) in broad.items():
        subset = frame.loc[frame["clock_minutes"].between(lower, upper)].copy()
        subset["meal_window"] = name
        candidates.append(subset)
    sessions = pd.concat(candidates, ignore_index=True) if candidates else frame
    if sessions.empty:
        return pd.DataFrame(columns=["resident", "date"])

    first_date = sessions.groupby("resident")["date"].transform("min")
    baseline = sessions.loc[
        sessions["date"] < first_date + pd.to_timedelta(baseline_days, unit="D")
    ]
    medians = (
        baseline.groupby(["resident", "meal_window"])["clock_minutes"]
        .median()
        .rename("personal_meal_median")
    )
    sessions = sessions.join(medians, on=["resident", "meal_window"])
    sessions["timing_deviation_minutes"] = (
        sessions["clock_minutes"] - sessions["personal_meal_median"]
    ).abs()
    sessions = sessions.loc[sessions["timing_deviation_minutes"].le(90)]
    daily = sessions.groupby(["resident", "date"])
    output = daily.agg(
        meal_session_count=("episode_id", "size"),
        kitchen_total_duration=("duration_minutes", "sum"),
        meal_time_variability=("timing_deviation_minutes", "mean"),
    ).reset_index()
    meal_columns = [f"probable_{meal}" for meal in broad]
    present = sessions.assign(value=1).pivot_table(
        index=["resident", "date"],
        columns="meal_window",
        values="value",
        aggfunc="max",
        fill_value=0,
    )
    present = present.reindex(columns=list(broad), fill_value=0)
    present.columns = meal_columns
    output = output.merge(
        present.reset_index(), how="left", on=["resident", "date"]
    )
    output[meal_columns] = output[meal_columns].fillna(0).astype(int)
    output["probable_meal_window_count"] = output[meal_columns].sum(axis=1).astype(int)
    output["missing_usual_meal_window"] = output[meal_columns].eq(0).sum(axis=1)
    return output


def build_daily_feature_table(
    episodes: pd.DataFrame,
    transitions: pd.DataFrame,
) -> pd.DataFrame:
    """Combine episode, transition, sleep, meal, and longitudinal features."""
    room = room_episode_features(episodes)
    transition = transition_features(episodes, transitions)
    sleep = sleep_features(episodes)
    meal = meal_session_features(episodes)

    daily = transition.merge(room, how="left", on=["resident", "date"])
    daily = daily.merge(sleep, how="left", on=["resident", "date"])
    daily = daily.merge(meal, how="left", on=["resident", "date"])
    count_columns = [
        "total_transitions",
        "night_transitions",
        "evening_transitions",
        "unique_rooms",
        "night_interruptions",
        "night_active_minutes",
        "night_bedroom_exits",
        "meal_session_count",
        "kitchen_total_duration",
        "probable_breakfast",
        "probable_lunch",
        "probable_dinner",
    ]
    for column in count_columns:
        if column in daily:
            daily[column] = daily[column].fillna(0)
    meal_flags = [
        column for column in (
            "probable_breakfast", "probable_lunch", "probable_dinner"
        ) if column in daily
    ]
    daily["missing_usual_meal_window"] = (
        daily[meal_flags].eq(0).sum(axis=1) if meal_flags else np.nan
    )

    longitudinal_columns = [
        column for column in (
            "total_transitions",
            "night_transitions",
            "evening_transitions",
            "transition_entropy",
            "unique_rooms",
            "total_active_minutes",
            "entrance_activity",
            "longest_daily_inactivity",
            "night_activity_span",
            "night_entrance_activity",
            "estimated_sleep_duration",
            "night_interruptions",
            "night_active_minutes",
            "night_bedroom_exits",
            "longest_overnight_inactivity",
            "wake_time_variability",
            "meal_session_count",
            "kitchen_total_duration",
            "meal_time_variability",
            "missing_usual_meal_window",
        ) if column in daily
    ]
    return add_longitudinal_features(daily, longitudinal_columns)


def add_longitudinal_features(
    daily: pd.DataFrame,
    feature_columns: list[str],
    baseline_days: int = 30,
) -> pd.DataFrame:
    """Add leakage-safe rolling, change, robust-z, and persistence features."""
    output = daily.sort_values(["resident", "date"]).copy()
    derived: dict[str, pd.Series] = {}
    for column in feature_columns:
        grouped = output.groupby("resident", group_keys=False)[column]
        historical = grouped.shift(1)
        rolling: dict[int, pd.Series] = {}
        for days in (7, 14, 30):
            rolling[days] = historical.groupby(
                output["resident"]
            ).transform(lambda values: values.rolling(days, min_periods=3).mean())
            derived[f"{column}_rolling_{days}_day_mean"] = rolling[days]
        derived[f"{column}_difference_7_vs_30"] = rolling[7] - rolling[30]
        baseline = historical.groupby(output["resident"]).transform(
            lambda values: values.expanding(baseline_days).median()
        )
        derived[f"{column}_percentage_change_from_baseline"] = (
            (output[column] - baseline) / baseline.replace(0, np.nan) * 100
        )
        median_30 = historical.groupby(output["resident"]).transform(
            lambda values: values.rolling(30, min_periods=7).median()
        )
        mad_30 = historical.groupby(output["resident"]).transform(
            lambda values: values.rolling(30, min_periods=7).apply(
                lambda window: np.median(np.abs(window - np.median(window))),
                raw=True,
            )
        )
        robust_z = 0.6745 * (output[column] - median_30) / mad_30.replace(0, np.nan)
        derived[f"{column}_30d_median"] = median_30
        derived[f"{column}_robust_z_score"] = robust_z
        derived[f"{column}_7d_change"] = output[column] - rolling[7]
        abnormal = robust_z.abs().ge(3.5)
        run_group = (~abnormal).groupby(output["resident"]).cumsum()
        derived[f"{column}_consecutive_abnormal_days"] = abnormal.groupby(
            [output["resident"], run_group]
        ).cumsum()
    return pd.concat([output, pd.DataFrame(derived, index=output.index)], axis=1)
