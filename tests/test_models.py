"""Tests for prospective anomaly-model fitting."""

import numpy as np
import pandas as pd

from digital_guardian.models import fit_anomaly_models, score_anomalies


def test_all_anomaly_methods_return_statistical_scores() -> None:
    rng = np.random.default_rng(42)
    feature_names = ["a", "b", "c"]
    baseline = pd.DataFrame(rng.normal(size=(30, 3)), columns=feature_names)
    prospective = pd.DataFrame([[8.0, 8.0, 8.0]], columns=feature_names)
    models = fit_anomaly_models(baseline, feature_names=feature_names)
    scores = score_anomalies(models, prospective)
    assert len(scores) == 1
    assert set(scores) == {
        "robust_z_anomaly_score",
        "isolation_forest_anomaly_score",
        "one_class_svm_anomaly_score",
        "local_outlier_factor_anomaly_score",
    }
    assert np.isfinite(scores.to_numpy()).all()
