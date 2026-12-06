"""Show prespecified paired counterfactual effects of the local LIF mechanisms."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import ROOT

OUT = ROOT / "results/mechanistic_adaptation_pulses"
MECHANISMS = ("rectangle", "input_depression_u1", "input_depression_u4", "intrinsic_b10", "intrinsic_b25")
LABELS = ("Rectangle", "Input u=1", "Input u=4", "Aftercurrent b=10", "Aftercurrent b=25")
COLORS = ("#a3adb6", "#bf833d", "#b49a50", "#9b72ad", "#b35d7e")


def main():
    with (OUT / "area_incremental_response.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    for a, area in enumerate(("CIP", "V3A")):
        ax = axes[a]
        for model, label, color in zip(MECHANISMS, LABELS, COLORS):
            subset = [row for row in rows if row["area"] == area and row["mechanism"] == model]
            values = []
            for gap in (.05, .15, .30):
                selected = [row for row in subset if np.isclose(float(row["gap_s"]), gap)]
                if len(selected) != 8:
                    raise AssertionError("Expected four recording sizes, two fixed graphs at each gap")
                values.append(np.mean([float(row["second_minus_first_evoked_mean_count"]) for row in selected]))
            ax.plot([50, 150, 300], values, color=color, marker="o", ms=4, lw=1.5, label=label)
        ax.axhline(0, color="#77828b", lw=.7)
        ax.set(title=area, xlabel="Gap between 100 ms pulses (ms)", xticks=[50, 150, 300])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("Second − first counterfactual response\n(spikes/unit in 100 ms)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Paired-pulse mechanism predictions · Local E/I circuits only\n"
                 "No matching real paired-pulse data · Fixed fold0 parameters · All five mechanisms retained",
                 fontsize=11, weight="bold")
    fig.savefig(OUT / "paired_recovery_effects.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
