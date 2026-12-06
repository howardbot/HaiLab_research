"""Display restricted synthetic-model recovery including unclassified cases."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import ROOT
from mechanistic_lif_fit_visual import FAMILIES

OUT = ROOT / "results/mechanistic_lif_recovery"
LABELS = ("Local E/I", "Shared only", "V3A → CIP", "CIP → V3A", "Bidirectional", "Bidirectional\n+ shared")


def read(name):
    with (OUT / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    rows = {row["true_family"]: row for row in read("confusion_counts")}
    totals = {row["family"]: int(row["n_cases"]) for row in read("class_metrics")}
    columns = (*FAMILIES, "unclassified")
    counts = np.array([[int(rows[family][column]) for column in columns] for family in FAMILIES])
    denominator = np.array([totals[family] for family in FAMILIES])
    np.testing.assert_array_equal(counts.sum(axis=1), denominator)
    percentages = 100 * counts / denominator[:, None]
    summary = next(row for row in read("summary") if row["level"] == "all")
    fig, ax = plt.subplots(figsize=(8.8, 5.7), constrained_layout=True)
    artist = ax.imshow(percentages, vmin=0, vmax=100, cmap="Blues", aspect="auto")
    ax.set(xticks=np.arange(7), xticklabels=[*LABELS, "Unclassified"],
           yticks=np.arange(6), yticklabels=LABELS,
           xlabel="Predicted simulated family", ylabel="Known generating family")
    ax.tick_params(axis="x", labelrotation=28, labelsize=9)
    for i in range(6):
        for j in range(7):
            ax.text(j, i, f"{percentages[i, j]:.0f}%", ha="center", va="center",
                    color="white" if percentages[i, j] > 50 else "#263b4b", fontsize=10)
    fig.colorbar(artist, ax=ax, shrink=.8, label="Share of every true-family case (%)")
    fig.suptitle(f"Known simulated structures: {100 * float(summary['accuracy']):.1f}% recovered\n"
                 "Training-only centroids · Fresh graphs · Fixed six-model alternatives",
                 fontsize=12, weight="bold")
    fig.savefig(OUT / "synthetic_family_confusion.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
