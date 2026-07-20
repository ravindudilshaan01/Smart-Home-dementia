"""Generate evaluation figures for controlled operational-pattern models."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, precision_recall_curve

from digital_guardian.injection import TARGET_COLUMNS

METRICS = Path("artifacts/metrics")
FIGURES = Path("artifacts/figures")
NAMES = {
    "nocturnal_routine_disruption": "Nocturnal disruption",
    "meal_routine_disruption": "Meal-routine disruption",
    "sustained_reduced_activity": "Reduced activity",
    "abnormal_exit_door_activity": "Exit-door activity",
}


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    comparison = pd.read_csv(METRICS / "model_comparison.csv")
    selection = pd.read_csv(METRICS / "selected_models.csv")
    predictions = pd.read_parquet(METRICS / "per_target_temporal_predictions.parquet")
    chosen = predictions.merge(selection[["target", "model"]], on=["target", "model"])

    plot = comparison.melt(
        id_vars=["target", "model"], value_vars=["f1", "balanced_accuracy", "pr_auc"],
        var_name="metric", value_name="score",
    )
    grid = sns.catplot(data=plot, x="model", y="score", hue="metric", col="target",
                       col_wrap=2, kind="bar", height=4, sharex=False)
    grid.set(ylim=(0, 1.05))
    grid.fig.suptitle("Controlled Operational-Pattern Model Comparison (not clinical accuracy)", y=1.03)
    grid.savefig(FIGURES / "model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(grid.fig)

    metric_names = ["precision", "recall", "f1", "balanced_accuracy", "pr_auc"]
    table = selection.set_index("target")[metric_names].rename(index=NAMES)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(table, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=1, ax=ax)
    ax.set_title("Selected Per-Target Model Metrics")
    save(fig, "per_target_metrics.png")

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, target in zip(axes.flat, TARGET_COLUMNS):
        data = chosen.loc[chosen["target"].eq(target)]
        precision, recall, _ = precision_recall_curve(data["truth"], data["probability"])
        score = selection.loc[selection["target"].eq(target), "pr_auc"].iloc[0]
        ax.plot(recall, precision, label=f"Mean fold PR-AUC = {score:.3f}")
        ax.axhline(data["truth"].mean(), ls="--", color="gray", label="Prevalence")
        ax.set(title=NAMES[target], xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.05))
        ax.legend(fontsize=8)
    fig.suptitle("Precision–Recall Curves — Controlled Scenarios")
    save(fig, "precision_recall_curves.png")

    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, target in zip(axes.flat, TARGET_COLUMNS):
        data = chosen.loc[chosen["target"].eq(target)]
        ConfusionMatrixDisplay.from_predictions(data["truth"], data["prediction"], ax=ax, colorbar=False)
        ax.set_title(NAMES[target])
    fig.suptitle("Selected Model Confusion Matrices")
    save(fig, "confusion_matrix.png")

    rows = []
    for target, data in chosen.groupby("target"):
        rows.append({"target": NAMES[target], "Accuracy": accuracy_score(data["truth"], data["prediction"]),
                     "Balanced accuracy": selection.loc[selection["target"].eq(target), "balanced_accuracy"].iloc[0]})
    fig, ax = plt.subplots(figsize=(9, 5))
    pd.DataFrame(rows).set_index("target").plot.bar(ax=ax)
    ax.set(ylim=(0, 1.05), xlabel="", ylabel="Score",
           title="Accuracy and Balanced Accuracy (controlled labels only)")
    save(fig, "accuracy_overview.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=selection, x="target", y="false_alerts_per_week", hue="model", ax=ax)
    ax.set(xlabel="", ylabel="False alerts per controlled negative week",
           title="Selected Model False-Alert Burden")
    ax.tick_params(axis="x", rotation=15)
    save(fig, "false_alert_rates.png")

    anomaly = pd.read_csv(METRICS / "controlled_anomaly_detection.csv")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=anomaly, x="severity", y="detection_rate", hue="method", ax=ax)
    ax.set(ylim=(0, 1.05), title="Anomaly Detection by Controlled Severity")
    save(fig, "anomaly_detection_by_severity.png")

    for path in sorted(FIGURES.glob("*.png")):
        print(f"{path.name}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
