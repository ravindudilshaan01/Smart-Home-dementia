"""Plot temporal persistence metrics and resident status counts."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

METRICS = Path("artifacts/metrics")
FIGURES = Path("artifacts/figures")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    metrics = pd.read_csv(METRICS / "persistence_metrics.csv")
    plot = metrics.melt(
        id_vars="target", value_vars=["precision", "recall", "f1"],
        var_name="metric", value_name="score",
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=plot, x="target", y="score", hue="metric", ax=ax)
    ax.set(ylim=(0, 1.05), xlabel="", title="Controlled Temporal Persistence Performance")
    ax.text(
        0.5, -0.2, "Controlled sequences only — not clinical detection accuracy",
        transform=ax.transAxes, ha="center",
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "persistence_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    predictions = pd.read_parquet(
        "artifacts/predictions/daily_predictions_with_persistence.parquet"
    )
    columns = [column for column in predictions if column.endswith("_persistence_level")]
    counts = pd.concat([
        predictions.groupby(["resident_id", column]).size().rename("days").reset_index()
        .rename(columns={column: "level"}).assign(target=column.removesuffix("_persistence_level"))
        for column in columns
    ])
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=counts, x="target", y="days", hue="level", estimator="sum", ax=ax)
    ax.set(xlabel="", ylabel="Resident-days", title="Temporal Status Distribution on Observed Daily Features")
    fig.tight_layout()
    fig.savefig(FIGURES / "persistence_status_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
