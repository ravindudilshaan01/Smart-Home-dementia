"""Run and save the reproducible five-day virtual-home demonstration."""

from pathlib import Path

from digital_guardian.virtual_home import (
    DEMO_SEQUENCE,
    events_to_predictions,
    simulate_sequence,
)


def main() -> None:
    output = Path("artifacts/simulator")
    output.mkdir(parents=True, exist_ok=True)
    frames, events = simulate_sequence(DEMO_SEQUENCE)
    features, predictions = events_to_predictions(events)
    frames.to_parquet(output / "movement_frames.parquet", index=False)
    events.to_parquet(output / "sensor_events.parquet", index=False)
    features.to_parquet(output / "daily_features.parquet", index=False)
    predictions.to_parquet(output / "daily_predictions_with_persistence.parquet", index=False)
    print(predictions[[
        "date", "nocturnal_probability", "nocturnal_daily_flag",
        "nocturnal_positive_count_5d", "nocturnal_persistence_level",
        "exit_door_temporal_status",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
