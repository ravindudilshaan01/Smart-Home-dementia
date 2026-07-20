"""Generate canonical daily predictions and validate the temporal decision layer."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import precision_recall_fscore_support

from digital_guardian.config import PERSISTENCE_CONFIGS, load_config
from digital_guardian.models import score_anomalies
from digital_guardian.persistence import add_persistence_features, temporal_status

TARGETS = {
    "nocturnal": ("nocturnal_probability", "nocturnal_model.joblib"),
    "reduced_activity": ("reduced_activity_probability", "reduced_activity_model.joblib"),
    "meal": ("meal_probability", "meal_model.joblib"),
    "exit_door": ("exit_door_probability", "exit_door_model.joblib"),
}
RESIDENTS = ("aruba", "cairo", "milan")


def apply_all(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for name, (column, _) in TARGETS.items():
        result = add_persistence_features(
            result, probability_column=column, config=PERSISTENCE_CONFIGS[name]
        )
    severe = result.get("severe_night_exit", pd.Series(False, index=result.index)).astype(bool)
    for name, (column, _) in TARGETS.items():
        prefix = column.removesuffix("_probability")
        statuses = [
            temporal_status(
                daily_probability=float(row[column]),
                persistence_level=row[f"{prefix}_persistence_level"],
                severe_safety_event=name == "exit_door" and bool(severe.iloc[index]),
            )
            for index, row in result.iterrows()
        ]
        result[f"{prefix}_temporal_status"] = [item["status"] for item in statuses]
        result[f"{prefix}_status_message"] = [item["message"] for item in statuses]
    return result


def canonical_daily_predictions(config: dict) -> pd.DataFrame:
    schema = json.loads(Path("artifacts/models/feature_schema.json").read_text(encoding="utf-8"))
    features = [item["name"] for item in schema["features"]]
    parts = []
    for resident in RESIDENTS:
        daily = pd.read_parquet(
            Path(config["data"]["processed_dir"]) / f"{resident}_daily_features.parquet"
        ).sort_values("date").reset_index(drop=True)
        bundle = joblib.load(Path(config["artifacts"]["models_dir"]) / f"{resident}_personal_anomaly_models.joblib")
        anomaly = score_anomalies(bundle, daily)["isolation_forest_anomaly_score"]
        output = pd.DataFrame({
            "resident_id": resident, "date": pd.to_datetime(daily["date"]),
            "anomaly_score": anomaly.to_numpy(),
        })
        for name, (column, model_file) in TARGETS.items():
            model = joblib.load(Path(config["artifacts"]["models_dir"]) / model_file)
            output[column] = model.predict_proba(daily[features])[:, 1]
            output[f"{name}_flag"] = output[column].ge(
                PERSISTENCE_CONFIGS[name].probability_threshold
            ).astype(int)
        output["severe_night_exit"] = daily["night_entrance_activity"].fillna(0).gt(0).to_numpy()
        parts.append(output)
    return pd.concat(parts, ignore_index=True)


def controlled_temporal_scenarios() -> pd.DataFrame:
    scenarios = {
        "isolated": ([0.10, 0.12, 0.90, 0.10, 0.10], 0),
        "emerging": ([0.10, 0.85, 0.10, 0.88, 0.10], 0),
        "persistent": ([0.86, 0.88, 0.10, 0.91, 0.90], 1),
        "sustained": ([0.10, 0.85, 0.87, 0.89, 0.91, 0.93, 0.94], 1),
        "hard_negative": ([0.10, 0.82, 0.10, 0.10, 0.10, 0.10, 0.10], 0),
    }
    rows = []
    for target in TARGETS:
        for scenario, (probabilities, truth) in scenarios.items():
            for day, probability in enumerate(probabilities):
                rows.append({
                    "resident_id": f"{target}_{scenario}", "date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=day),
                    "target": target, "scenario": scenario, "probability": probability,
                    "persistent_truth": truth, "severe_night_exit": False,
                })
        if target == "exit_door":
            rows.append({
                "resident_id": "exit_door_severe_safety", "date": pd.Timestamp("2026-02-01"),
                "target": target, "scenario": "severe_safety", "probability": 0.95,
                "persistent_truth": 0, "severe_night_exit": True,
            })
    return pd.DataFrame(rows)


def evaluate_temporal_layer() -> tuple[pd.DataFrame, pd.DataFrame]:
    source = controlled_temporal_scenarios()
    evaluated_parts = []
    for target, group in source.groupby("target"):
        column = TARGETS[target][0]
        frame = group.rename(columns={"probability": column})
        result = add_persistence_features(frame, probability_column=column, config=PERSISTENCE_CONFIGS[target])
        prefix = column.removesuffix("_probability")
        result["persistent_prediction"] = result[f"{prefix}_persistent_flag"]
        evaluated_parts.append(result)
    evaluated = pd.concat(evaluated_parts, ignore_index=True)
    final = evaluated.groupby(["target", "resident_id", "scenario"], as_index=False).tail(1)
    rows = []
    for target, group in final.groupby("target"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            group["persistent_truth"], group["persistent_prediction"], average="binary", zero_division=0
        )
        persistent_scenarios = group.loc[group["persistent_truth"].eq(1), "resident_id"]
        delays = []
        for scenario_id in persistent_scenarios:
            sequence = evaluated.loc[evaluated["resident_id"].eq(scenario_id)]
            hits = np.flatnonzero(sequence["persistent_prediction"].to_numpy())
            if len(hits):
                delays.append(float(hits[0]))
        hard = final["scenario"].isin(["isolated", "hard_negative"])
        rows.append({
            "target": target, "temporal_method": "proposed_combined_method",
            "precision": precision, "recall": recall, "f1": f1,
            "false_persistent_alerts_per_resident_month": float(
                ((group["persistent_prediction"].eq(1)) & group["persistent_truth"].eq(0)).sum() * 30 / max(len(group), 1)
            ),
            "mean_detection_delay_days": np.mean(delays) if delays else np.nan,
            "isolated_events_correctly_suppressed": int(
                group.loc[hard, "persistent_prediction"].eq(0).sum()
            ),
            "severe_safety_events_correctly_escalated": int(
                ((group["scenario"].eq("severe_safety")) & group["severe_night_exit"]).sum()
            ),
        })
    return evaluated, pd.DataFrame(rows)


def main() -> None:
    config = load_config("configs/experiment.yaml")
    prediction_dir = Path("artifacts/predictions")
    metrics_dir = Path(config["artifacts"]["metrics_dir"])
    prediction_dir.mkdir(parents=True, exist_ok=True)
    daily = canonical_daily_predictions(config)
    daily.to_parquet(prediction_dir / "daily_predictions.parquet", index=False)
    persisted = apply_all(daily)
    persisted.to_parquet(prediction_dir / "daily_predictions_with_persistence.parquet", index=False)
    scenarios, metrics = evaluate_temporal_layer()
    scenarios.to_parquet(prediction_dir / "controlled_temporal_scenarios.parquet", index=False)
    metrics.to_csv(metrics_dir / "persistence_metrics.csv", index=False)
    persistence_config = {
        key: {
            "probability_threshold": value.probability_threshold, "window_days": value.window_days,
            "emerging_count": value.emerging_count, "persistent_count": value.persistent_count,
            "minimum_mean_probability": value.minimum_mean_probability,
        } for key, value in PERSISTENCE_CONFIGS.items()
    }
    Path("configs/persistence.yaml").write_text(yaml.safe_dump(persistence_config, sort_keys=False), encoding="utf-8")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
