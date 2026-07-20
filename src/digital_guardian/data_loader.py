"""Load raw ambient smart-home sensor events without changing their meaning."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

BASE_COLUMNS = ["date", "time", "sensor", "state"]


def load_casas_csv(path: str | Path, resident: str) -> pd.DataFrame:
    """Load a four- or five-column CASAS CSV and retain its source order.

    The Kaggle derivative normally contains four columns and therefore no
    activity annotation. A fifth column, when present, is retained as
    ``activity_label``.
    """
    csv_path = Path(path)
    preview = pd.read_csv(csv_path, header=None, nrows=10)
    if preview.shape[1] not in (4, 5):
        raise ValueError(
            f"{csv_path} has {preview.shape[1]} columns; expected 4 or 5"
        )

    columns = BASE_COLUMNS + (["activity_label"] if preview.shape[1] == 5 else [])
    events = pd.read_csv(csv_path, header=None, names=columns, dtype="string")
    events.insert(0, "source_row", range(len(events)))
    events.insert(0, "resident", resident.lower())
    return events


def load_casas_annotation_intervals(path: str | Path) -> pd.DataFrame:
    """Parse begin/end activity markers from an original CASAS text file."""
    open_intervals: dict[str, list[pd.Timestamp]] = {}
    rows: list[dict[str, object]] = []
    with Path(path).open(encoding="utf-8", errors="replace") as stream:
        for line_number, line in enumerate(stream, 1):
            parts = line.split()
            if len(parts) < 6 or parts[-1].casefold() not in {"begin", "end"}:
                continue
            timestamp = pd.to_datetime(
                f"{parts[0]} {parts[1]}", format="mixed", errors="coerce"
            )
            if pd.isna(timestamp):
                continue
            activity = " ".join(parts[4:-1]).strip()
            marker = parts[-1].casefold()
            if marker == "begin":
                open_intervals.setdefault(activity, []).append(timestamp)
            elif open_intervals.get(activity):
                start = open_intervals[activity].pop()
                if timestamp >= start:
                    rows.append(
                        {
                            "activity": activity,
                            "start_time": start,
                            "end_time": timestamp,
                            "duration_minutes": (
                                timestamp - start
                            ).total_seconds()
                            / 60,
                            "end_line": line_number,
                        }
                    )
    return pd.DataFrame(rows).sort_values("start_time").reset_index(drop=True)
