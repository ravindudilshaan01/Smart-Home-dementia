"""Data-quality audit for CASAS resident event streams."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .cleaning import impossible_state_mask, normalize_events, repeated_on_mask

EXPECTED_SENSORS: dict[str, set[str]] = {
    "aruba": {
        "Bathroom", "Bedroom", "DiningRoom", "GuestRoom", "Kitchen",
        "LivingRoom", "LoungeChair", "OtherRoom", "OutsideDoor", "WorkArea",
    },
    "cairo": {
        "Bedroom", "GuestRoom", "Hall", "Kitchen", "LivingRoom", "OtherRoom",
        "OutsideDoor", "WorkArea",
    },
    "milan": {
        "Bathroom", "Bedroom", "DiningRoom", "Kitchen", "LivingRoom",
        "LoungeChair", "OtherRoom", "OutsideDoor", "WorkArea",
    },
}


@dataclass(frozen=True)
class AuditResult:
    resident: str
    number_of_events: int
    number_of_days: int
    sensor_count: int
    sensor_types: str
    date_range: str
    missing_values: int
    duplicate_events: int
    unknown_sensor_ids: str
    annotation_coverage: float | None
    timestamps_out_of_order: int
    impossible_states: int
    repeated_on_events: int
    sensor_naming_inconsistencies: int
    incomplete_days: int
    annotations_crossing_midnight: int | None
    used_for: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _out_of_order_count(events: pd.DataFrame) -> int:
    timestamps = events["timestamp"]
    return int((timestamps.diff().dt.total_seconds() < 0).sum())


def _naming_inconsistency_count(events: pd.DataFrame) -> int:
    raw = events["sensor"].astype("string")
    canonical = raw.str.strip().str.casefold()
    variants = (
        pd.DataFrame({"raw": raw, "canonical": canonical})
        .dropna()
        .drop_duplicates()
        .groupby("canonical")["raw"]
        .nunique()
    )
    return int((variants - 1).clip(lower=0).sum())


def _incomplete_day_count(events: pd.DataFrame) -> int:
    valid = events.dropna(subset=["timestamp"])
    counts = valid.groupby(valid["timestamp"].dt.date).size()
    if counts.empty:
        return 0
    threshold = 0.2 * counts.median()
    incomplete_dates = set(counts[counts < threshold].index)
    first, last = valid["timestamp"].min(), valid["timestamp"].max()
    # Boundary dates are incomplete when capture begins after 01:00 or ends
    # before 23:00. The rule is intentionally explicit and auditable.
    if first.hour >= 1:
        incomplete_dates.add(first.date())
    if last.hour < 23:
        incomplete_dates.add(last.date())
    return len(incomplete_dates)


def _annotation_crossings(events: pd.DataFrame) -> int | None:
    if "activity_label" not in events:
        return None
    annotated = events.dropna(subset=["timestamp", "activity_label"]).copy()
    if annotated.empty:
        return 0
    annotated = annotated.sort_values(["timestamp", "source_row"])
    new_run = annotated["activity_label"].ne(annotated["activity_label"].shift())
    annotated["run"] = new_run.cumsum()
    spans = annotated.groupby("run")["timestamp"].agg(["min", "max"])
    return int((spans["min"].dt.date != spans["max"].dt.date).sum())


def audit_events(events: pd.DataFrame, resident: str, used_for: str) -> AuditResult:
    """Compute a transparent resident-level audit before any cleaning."""
    normalized = normalize_events(events)
    valid_time = normalized.dropna(subset=["timestamp"])
    sensors = sorted(normalized["sensor"].dropna().unique().tolist())
    expected = EXPECTED_SENSORS.get(resident.lower(), set())
    unknown = sorted(set(sensors) - expected)
    labels = normalized.get("activity_label")
    coverage = None if labels is None else float(labels.notna().mean())
    min_date = valid_time["timestamp"].min()
    max_date = valid_time["timestamp"].max()

    return AuditResult(
        resident=resident.lower(),
        number_of_events=len(normalized),
        number_of_days=int(valid_time["timestamp"].dt.date.nunique()),
        sensor_count=len(sensors),
        sensor_types="|".join(sensors),
        date_range=(
            f"{min_date.isoformat()} / {max_date.isoformat()}"
            if pd.notna(min_date) else ""
        ),
        missing_values=int(normalized.isna().sum().sum()),
        duplicate_events=int(
            normalized.duplicated(
                subset=["timestamp", "sensor", "state"], keep="first"
            ).sum()
        ),
        unknown_sensor_ids="|".join(unknown),
        annotation_coverage=coverage,
        timestamps_out_of_order=_out_of_order_count(normalized),
        impossible_states=int(impossible_state_mask(normalized).sum()),
        repeated_on_events=int(repeated_on_mask(normalized).sum()),
        sensor_naming_inconsistencies=_naming_inconsistency_count(events),
        incomplete_days=_incomplete_day_count(normalized),
        annotations_crossing_midnight=_annotation_crossings(normalized),
        used_for=used_for,
    )


def layout_comparison(results: list[AuditResult]) -> pd.DataFrame:
    """Create a resident-by-sensor presence matrix."""
    rows = []
    for result in results:
        sensors = set(result.sensor_types.split("|")) if result.sensor_types else set()
        for sensor in sorted(set().union(*EXPECTED_SENSORS.values())):
            rows.append(
                {"resident": result.resident, "sensor": sensor, "present": sensor in sensors}
            )
    return pd.DataFrame(rows)


def save_audit(results: list[AuditResult], output_dir: str | Path) -> pd.DataFrame:
    """Save machine-readable audit and layout tables."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(result.as_dict() for result in results)
    summary.to_csv(destination / "data_audit_summary.csv", index=False)
    summary.to_json(
        destination / "data_audit_summary.json", orient="records", indent=2
    )
    layout_comparison(results).to_csv(
        destination / "resident_layout_comparison.csv", index=False
    )
    return summary
