"""Build controlled ground truth and evaluate personalised anomaly methods."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from digital_guardian.config import load_config
from digital_guardian.injection import build_controlled_anomaly_dataset
from digital_guardian.models import fit_anomaly_models, score_anomalies

RESIDENTS = ("aruba", "cairo", "milan")
METHOD_COLUMNS = {
    "robust_z": "robust_z_anomaly_score",
    "isolation_forest": "isolation_forest_anomaly_score",
    "one_class_svm": "one_class_svm_anomaly_score",
    "local_outlier_factor": "local_outlier_factor_anomaly_score",
}


def main() -> None:
    config = load_config("configs/experiment.yaml")
    seed = config["project"]["random_seed"]
    baseline_days = config["controlled_anomalies"]["cross_resident_baseline_days"]
    contamination = config["model"]["contamination"]
    n_estimators = config["model"]["n_estimators"]
    processed_dir = Path(config["data"]["processed_dir"])
    metrics_dir = Path(config["artifacts"]["metrics_dir"])
    models_dir = Path(config["artifacts"]["models_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    controlled_parts = []
    metric_rows = []
    sensitivity_rows = []
    for resident in RESIDENTS:
        daily = pd.read_parquet(
            processed_dir / f"{resident}_daily_features.parquet"
        ).sort_values("date").reset_index(drop=True)
        controlled = build_controlled_anomaly_dataset(
            daily, baseline_days=baseline_days, random_seed=seed
        )
        controlled_parts.append(controlled)

        baseline = daily.iloc[:baseline_days]
        models = fit_anomaly_models(
            baseline,
            random_state=seed,
            contamination=contamination,
            n_estimators=n_estimators,
        )
        baseline_scores = score_anomalies(models, baseline)
        prospective = controlled.loc[
            controlled["date"].gt(daily.iloc[baseline_days - 1]["date"])
        ].reset_index(drop=True)
        scores = score_anomalies(models, prospective)
        evaluated = pd.concat(
            [prospective[["date", "source", "scenario", "severity"]], scores], axis=1
        )
        for method, score_column in METHOD_COLUMNS.items():
            threshold = baseline_scores[score_column].quantile(0.95)
            flags = evaluated[score_column].gt(threshold)
            normal = evaluated["source"].isin(["real_normal", "hard_negative"])
            false_alerts = int((flags & normal).sum())
            normal_weeks = max(normal.sum() / 7, 1 / 7)
            stability = evaluated.loc[normal, score_column].diff().abs().median()
            for (source, severity), group in evaluated.loc[~normal].groupby(["source", "severity"]):
                source_flags = flags.loc[group.index]
                metric_rows.append(
                    {
                        "resident": resident,
                        "method": method,
                        "anomaly_type": source,
                        "severity": severity,
                        "detection_rate": source_flags.mean(),
                        "detected": int(source_flags.sum()),
                        "injected_days": len(group),
                        "false_alerts_per_normal_week": false_alerts / normal_weeks,
                        "mean_detection_delay_days_detected": (
                            0.0 if source_flags.any() else np.nan
                        ),
                        "undetected_injections": int((~source_flags).sum()),
                        "score_stability_median_abs_change": stability,
                    }
                )

        for candidate in (0.01, 0.05, 0.10):
            sensitivity_model = fit_anomaly_models(
                baseline,
                random_state=seed,
                contamination=candidate,
                n_estimators=n_estimators,
            )
            base = score_anomalies(sensitivity_model, baseline)
            test = score_anomalies(sensitivity_model, prospective)
            column = "isolation_forest_anomaly_score"
            threshold = base[column].quantile(0.95)
            flags = test[column].gt(threshold)
            sensitivity_rows.append(
                {
                    "resident": resident,
                    "contamination": candidate,
                    "injected_detection_rate": flags[
                        ~prospective["source"].isin(["real_normal", "hard_negative"])
                    ].mean(),
                    "normal_false_alert_rate": flags[
                        prospective["source"].isin(["real_normal", "hard_negative"])
                    ].mean(),
                }
            )
        joblib.dump(models, models_dir / f"{resident}_personal_anomaly_models.joblib")

    controlled_all = pd.concat(controlled_parts, ignore_index=True)
    controlled_all.to_parquet(
        processed_dir / "controlled_anomaly_dataset.parquet", index=False
    )
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(metrics_dir / "controlled_anomaly_detection.csv", index=False)
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(
        metrics_dir / "isolation_forest_contamination_sensitivity.csv", index=False
    )
    experiment = {
        "experiment_id": "experiment_001",
        "evidence_level": 2,
        "description": "Resident-specific controlled daily-feature anomaly injection",
        "residents": list(RESIDENTS),
        "baseline_days": baseline_days,
        "random_seed": seed,
        "models": list(METHOD_COLUMNS),
        "clinical_ground_truth": False,
        "interpretation": (
            "Detection of controlled feature perturbations, not dementia "
            "detection or clinical performance."
        ),
        "outputs": {
            "controlled_dataset": "data/processed/controlled_anomaly_dataset.parquet",
            "metrics": "artifacts/metrics/controlled_anomaly_detection.csv",
        },
    }
    (metrics_dir / "experiment_001.json").write_text(
        json.dumps(experiment, indent=2), encoding="utf-8"
    )
    # Preserve the requested canonical Isolation Forest artifact using Aruba's
    # resident-specific fitted bundle; its manifest identifies the scope.
    aruba_bundle = joblib.load(models_dir / "aruba_personal_anomaly_models.joblib")
    joblib.dump(aruba_bundle.isolation_forest, models_dir / "isolation_forest.joblib")
    complete_pipeline = Pipeline([
        ("preprocessing", aruba_bundle.preprocessing),
        ("isolation_forest", aruba_bundle.isolation_forest),
    ])
    joblib.dump(complete_pipeline, models_dir / "isolation_forest_pipeline.joblib")
    robust_baseline = {
        "resident": "aruba",
        "baseline_days": baseline_days,
        "feature_names": aruba_bundle.feature_names,
        "median": aruba_bundle.robust_median.tolist(),
        "mad": aruba_bundle.robust_mad.tolist(),
        "interpretation": "Personal statistical baseline; not a clinical diagnostic reference.",
    }
    (models_dir / "robust_baseline.json").write_text(
        json.dumps(robust_baseline, indent=2), encoding="utf-8"
    )
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
