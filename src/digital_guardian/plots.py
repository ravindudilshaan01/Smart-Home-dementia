"""Generate research figures from measured experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_multilabel_confusion_matrices(
    predictions: pd.DataFrame,
    target_names: list[str],
    output_path: str | Path,
) -> None:
    """Save one confusion matrix per operational target."""
    figure, axes = plt.subplots(2, 2, figsize=(10, 8))
    for axis, target in zip(axes.flat, target_names):
        matrix = confusion_matrix(
            predictions[f"true_{target}"],
            predictions[f"pred_{target}"],
            labels=[0, 1],
        )
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=axis,
            xticklabels=["No", "Yes"],
            yticklabels=["No", "Yes"],
        )
        axis.set_title(target.replace("_", " ").title())
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Controlled truth")
    figure.suptitle(
        "Leakage-Reduced Multi-Label Agreement\n"
        "Controlled feature injections; not clinical ground truth"
    )
    figure.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(figure)
