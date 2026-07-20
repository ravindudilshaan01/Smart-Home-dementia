import pandas as pd
import pytest

from digital_guardian.persistence import (
    PersistenceConfig,
    add_persistence_features,
    temporal_status,
)


def frame(values):
    return pd.DataFrame({
        "resident_id": "r1",
        "date": pd.date_range("2026-01-01", periods=len(values)),
        "nocturnal_probability": values,
    })


def test_isolated_emerging_and_persistent_levels():
    config = PersistenceConfig(0.7, 5, 2, 3, 0.6)
    result = add_persistence_features(
        frame([0.2, 0.8, 0.2, 0.9, 0.95]),
        probability_column="nocturnal_probability",
        config=config,
    )
    assert result.loc[1, "nocturnal_persistence_level"] == "isolated"
    assert result.loc[3, "nocturnal_persistence_level"] == "emerging"
    assert result.loc[4, "nocturnal_persistence_level"] == "persistent"
    assert result.loc[4, "nocturnal_consecutive_days"] == 2


def test_resident_windows_do_not_mix():
    data = pd.concat([frame([0.9, 0.9]), frame([0.1, 0.1]).assign(resident_id="r2")])
    result = add_persistence_features(
        data, probability_column="nocturnal_probability",
        config=PersistenceConfig(0.7, 5, 2, 3),
    )
    assert result.loc[result.resident_id.eq("r2"), "nocturnal_positive_count_5d"].max() == 0


def test_missing_columns_rejected():
    with pytest.raises(ValueError):
        add_persistence_features(
            pd.DataFrame({"date": []}), probability_column="x_probability",
            config=PersistenceConfig(0.7, 5, 2, 3),
        )


def test_safety_override():
    status = temporal_status(
        daily_probability=0.2, persistence_level="normal", severe_safety_event=True
    )
    assert status["status"] == "immediate_safety_alert"
    assert "dementia detected" not in status["message"].casefold()
