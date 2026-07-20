"""Train leakage-safe per-target operational-pattern classifiers."""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from digital_guardian.config import load_config
from digital_guardian.evaluation import assert_leakage_safe_features, expanding_window_splits
from digital_guardian.injection import TARGET_COLUMNS
from digital_guardian.models import build_binary_pipeline

RESIDENTS = ("aruba", "cairo", "milan")
LEAKAGE_REDUCED_FEATURES = [
    "estimated_sleep_duration", "wake_time_variability", "evening_transitions",
    "transition_entropy", "unique_rooms", "night_bedroom_exits",
    "longest_overnight_inactivity", "meal_time_variability",
    "estimated_sleep_duration_robust_z_score",
    "evening_transitions_robust_z_score", "transition_entropy_robust_z_score",
    "wake_time_variability_7d_change",
]
ALIASES = {
    TARGET_COLUMNS[0]: "nocturnal_model.joblib",
    TARGET_COLUMNS[1]: "meal_model.joblib",
    TARGET_COLUMNS[2]: "reduced_activity_model.joblib",
    TARGET_COLUMNS[3]: "exit_door_model.joblib",
}
SIMPLICITY = {"logistic_regression": 0, "random_forest": 1, "extra_trees": 2}


def _adaptive_folds(number_of_days: int) -> list[dict[str, int]]:
    cuts = [max(10, int(number_of_days * part)) for part in (0.50, 0.65, 0.80)]
    tests = [int(number_of_days * 0.65), int(number_of_days * 0.80), number_of_days]
    return [
        {"train_end_day": end, "test_start_day": end + 1, "test_end_day": test}
        for end, test in zip(cuts, tests) if test > end
    ]


def _metrics(y: np.ndarray, prediction: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    negative_weeks = max((tn + fp) / 7, 1 / 7)
    return {
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction, zero_division=0),
        "f1": f1_score(y, prediction, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, prediction),
        "pr_auc": average_precision_score(y, probability),
        "false_positive_rate": fp / (fp + tn) if fp + tn else np.nan,
        "false_alerts_per_week": fp / negative_weeks,
        "support": int(y.sum()),
        "n_test": len(y),
    }


def main() -> None:
    config = load_config("configs/experiment.yaml")
    seed = config["project"]["random_seed"]
    processed = Path(config["data"]["processed_dir"])
    metrics_dir = Path(config["artifacts"]["metrics_dir"])
    models_dir = Path(config["artifacts"]["models_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    controlled = pd.read_parquet(processed / "controlled_anomaly_dataset.parquet")
    features = [name for name in LEAKAGE_REDUCED_FEATURES if name in controlled]
    assert_leakage_safe_features(features, TARGET_COLUMNS)

    metric_rows: list[dict[str, object]] = []
    prediction_rows: list[pd.DataFrame] = []
    for resident in RESIDENTS:
        frame = controlled.loc[controlled["resident"].eq(resident)].reset_index(drop=True)
        days = frame["date"].nunique()
        folds = config["validation"]["folds"] if resident == "aruba" else _adaptive_folds(days)
        for train_idx, test_idx, fold in expanding_window_splits(frame["date"], folds):
            train_groups = set(frame.loc[train_idx, "group_id"])
            test_groups = set(frame.loc[test_idx, "group_id"])
            if train_groups & test_groups:
                raise RuntimeError("source-day leakage detected")
            for target in TARGET_COLUMNS:
                for model_name in config["classification"]["models"]:
                    pipeline = build_binary_pipeline(model_name, seed)
                    y_train = frame.loc[train_idx, target].astype(int)
                    y_test = frame.loc[test_idx, target].astype(int).to_numpy()
                    pipeline.fit(frame.loc[train_idx, features], y_train)
                    pred = pipeline.predict(frame.loc[test_idx, features]).astype(int)
                    probability = pipeline.predict_proba(frame.loc[test_idx, features])[:, 1]
                    metric_rows.append({
                        "experiment": "leakage_reduced_per_target",
                        "resident": resident, "target": target,
                        "model": model_name, "fold": fold,
                        **_metrics(y_test, pred, probability),
                    })
                    part = frame.loc[test_idx, [
                        "resident", "date", "source", "scenario", "severity",
                        "group_id", "scenario_id",
                    ]].copy()
                    part["target"] = target
                    part["model"] = model_name
                    part["fold"] = fold
                    part["truth"] = y_test
                    part["prediction"] = pred
                    part["probability"] = probability
                    prediction_rows.append(part)

    fold_metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    comparison = fold_metrics.groupby(["target", "model"], as_index=False).agg(
        precision=("precision", "mean"), recall=("recall", "mean"), f1=("f1", "mean"),
        balanced_accuracy=("balanced_accuracy", "mean"), pr_auc=("pr_auc", "mean"),
        false_positive_rate=("false_positive_rate", "mean"),
        false_alerts_per_week=("false_alerts_per_week", "mean"),
        pr_auc_std=("pr_auc", "std"),
    )
    comparison["simplicity_rank"] = comparison["model"].map(SIMPLICITY)
    selection_rows = []
    for target, candidates in comparison.groupby("target"):
        eligible = candidates.loc[candidates["false_alerts_per_week"].le(1)]
        pool = eligible if not eligible.empty else candidates
        selected = pool.sort_values(
            ["pr_auc", "false_alerts_per_week", "balanced_accuracy", "pr_auc_std", "simplicity_rank"],
            ascending=[False, True, False, True, True],
        ).iloc[0]
        selection_rows.append(selected)
    selection = pd.DataFrame(selection_rows)

    for _, chosen in selection.iterrows():
        target, model_name = chosen["target"], chosen["model"]
        pipeline = build_binary_pipeline(model_name, seed)
        pipeline.fit(controlled[features], controlled[target].astype(int))
        joblib.dump(pipeline, models_dir / ALIASES[target])
        descriptive = target.replace("_routine_disruption", "").replace(
            "sustained_", "").replace("abnormal_", "")
        joblib.dump(pipeline, models_dir / f"{descriptive}_{model_name}.joblib")

    schema = {
        "model_version": "experiment_002",
        "training_date": str(date.today()),
        "scope": "controlled operational behavioural pattern classification",
        "clinical_ground_truth": False,
        "baseline_period_days": config["model"]["baseline_days"],
        "features": [{"name": feature, "dtype": str(controlled[feature].dtype)} for feature in features],
        "targets": TARGET_COLUMNS,
        "selected_models": dict(zip(selection["target"], selection["model"])),
    }
    (models_dir / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    fold_metrics.to_csv(metrics_dir / "per_target_metrics.csv", index=False)
    comparison.to_csv(metrics_dir / "model_comparison.csv", index=False)
    fold_metrics.to_csv(metrics_dir / "cross_resident_metrics.csv", index=False)
    fold_metrics[["resident", "target", "model", "fold", "false_positive_rate", "false_alerts_per_week"]].to_csv(
        metrics_dir / "false_alert_rates.csv", index=False
    )
    selection.to_csv(metrics_dir / "selected_models.csv", index=False)
    predictions.to_parquet(metrics_dir / "per_target_temporal_predictions.parquet", index=False)
    shutil.copyfile("configs/experiment.yaml", metrics_dir / "experiment_config.yaml")
    experiment = {
        "experiment_id": "experiment_002", "clinical_ground_truth": False,
        "validation": "resident-stratified grouped expanding-window",
        "grouping": "resident-day group_id", "features": features,
        "selection_priority": ["pr_auc", "false_alerts_per_week", "balanced_accuracy", "cross-resident stability", "simplicity"],
    }
    (metrics_dir / "experiment_002.json").write_text(json.dumps(experiment, indent=2), encoding="utf-8")
    print(selection[["target", "model", "pr_auc", "balanced_accuracy", "false_alerts_per_week"]].to_string(index=False))


if __name__ == "__main__":
    main()
