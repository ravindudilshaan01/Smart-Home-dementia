"""Fit resident-specific behavioural deviation models prospectively."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import OneClassSVM

ANOMALY_FEATURES = [
    "total_active_minutes",
    "total_transitions",
    "night_transitions",
    "transition_entropy",
    "unique_rooms",
    "longest_daily_inactivity",
    "estimated_sleep_duration",
    "night_active_minutes",
    "night_bedroom_exits",
    "meal_session_count",
    "kitchen_total_duration",
    "missing_usual_meal_window",
    "entrance_activity",
]


@dataclass
class FittedAnomalyModels:
    preprocessing: Pipeline
    isolation_forest: IsolationForest
    one_class_svm: OneClassSVM
    local_outlier_factor: LocalOutlierFactor
    robust_median: np.ndarray
    robust_mad: np.ndarray
    feature_names: list[str]


def _robust_score(
    values: np.ndarray, median: np.ndarray, mad: np.ndarray
) -> np.ndarray:
    denominator = np.where(mad == 0, np.nan, mad)
    z = np.abs(0.6745 * (values - median) / denominator)
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    return np.sqrt(np.mean(np.square(z), axis=1))


def fit_anomaly_models(
    baseline: pd.DataFrame,
    feature_names: list[str] | None = None,
    random_state: int = 42,
    contamination: float | str = 0.05,
    n_estimators: int = 300,
) -> FittedAnomalyModels:
    """Fit preprocessing and four novelty detectors on baseline data only."""
    names = feature_names or ANOMALY_FEATURES
    raw = baseline[names].astype(float)
    preprocessing = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    scaled = preprocessing.fit_transform(raw)
    isolation_forest = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    ).fit(scaled)
    one_class_svm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(scaled)
    neighbors = min(20, max(2, len(baseline) - 1))
    local_outlier_factor = LocalOutlierFactor(
        n_neighbors=neighbors,
        novelty=True,
        contamination="auto",
    ).fit(scaled)
    imputed = preprocessing.named_steps["imputer"].transform(raw)
    median = np.median(imputed, axis=0)
    mad = np.median(np.abs(imputed - median), axis=0)
    return FittedAnomalyModels(
        preprocessing=preprocessing,
        isolation_forest=isolation_forest,
        one_class_svm=one_class_svm,
        local_outlier_factor=local_outlier_factor,
        robust_median=median,
        robust_mad=mad,
        feature_names=names,
    )


def score_anomalies(
    models: FittedAnomalyModels,
    daily: pd.DataFrame,
) -> pd.DataFrame:
    """Return statistical anomaly scores where larger means more unusual."""
    raw = daily[models.feature_names].astype(float)
    scaled = models.preprocessing.transform(raw)
    imputed = models.preprocessing.named_steps["imputer"].transform(raw)
    return pd.DataFrame(
        {
            "robust_z_anomaly_score": _robust_score(
                imputed, models.robust_median, models.robust_mad
            ),
            "isolation_forest_anomaly_score": -models.isolation_forest.decision_function(
                scaled
            ),
            "one_class_svm_anomaly_score": -models.one_class_svm.decision_function(
                scaled
            ),
            "local_outlier_factor_anomaly_score": -models.local_outlier_factor.decision_function(
                scaled
            ),
        },
        index=daily.index,
    )


def build_multilabel_pipeline(
    model_name: str,
    random_state: int = 42,
) -> Pipeline:
    """Create a fold-local preprocessing and multi-label model pipeline."""
    if model_name == "logistic_regression":
        estimator = LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=random_state
        )
        scaler: object = StandardScaler()
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
        scaler = "passthrough"
    elif model_name == "extra_trees":
        estimator = ExtraTreesClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
        scaler = "passthrough"
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("scaler", scaler),
            ("classifier", MultiOutputClassifier(estimator, n_jobs=1)),
        ]
    )


def build_binary_pipeline(model_name: str, random_state: int = 42) -> Pipeline:
    """Create a fold-local pipeline for one operational pattern target."""
    multi = build_multilabel_pipeline(model_name, random_state)
    classifier = multi.named_steps["classifier"].estimator
    return Pipeline(
        [
            ("imputer", multi.named_steps["imputer"]),
            ("scaler", multi.named_steps["scaler"]),
            ("classifier", classifier),
        ]
    )
