"""Paired counterfactual responses in the paired arrival/rise hypotheses."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import ROOT

OUT = ROOT / "results/mechanistic_phase_rise_pulses"
MODELS = ("rise5", "advance5_rise5", "advance10_rise10")
LABELS = ("Original arrival + rise 5 ms", "Earlier 5 ms + rise 5 ms", "Earlier 10 ms + rise 10 ms")
COLORS = ("#a5adb3", "#5e99b6", "#9279b5")


def main():
    with (OUT / "five_model_area_incremental_response.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), constrained_layout=True)
    for ax, area in zip(axes, ("CIP", "V3A")):
        for model, label, color in zip(MODELS, LABELS, COLORS):
            ys = []
            for gap in (.05, .15, .30):
                selected = [row for row in rows if row["area"] == area and row["mechanism"] == model and np.isclose(float(row["gap_s"]), gap)]
                assert len(selected) == 8, "Four pairs and two graphs per gap required"
                ys.append(np.mean([float(row["second_minus_first_evoked_mean_count"]) for row in selected]))
            ax.plot([50, 150, 300], ys, color=color, marker="o", ms=4, lw=1.7, label=label)
        ax.axhline(0, color="#7f8992", lw=.7)
        ax.set(title=area, xlabel="Gap between 100 ms pulses (ms)", xticks=[50, 150, 300])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("Second − first counterfactual response\n(spikes/unit in 100 ms)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Paired command arrival and rise · State memory retained\n"
                 "No matching real paired-pulse data · Fitting failures retained", fontsize=11, weight="bold")
    fig.savefig(OUT / "paired_phase_rise_effects.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
