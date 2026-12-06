"""Plot pulse predictions with fixed width or fixed total input duration."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import ROOT
from mechanistic_lif_fit_visual import FAMILIES, LABELS, COLORS

OUT = ROOT / "results/simulation_network/mechanistic_lif_fit_pulses"


def main():
    with (OUT / "area_count_metrics.csv").open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["window"] == "response"]
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.0), constrained_layout=True)
    controls = ("fixed_80ms_width", "fixed_320ms_total_on")
    titles = ("A  Fixed width: total duration increases", "B  Fixed total duration: timing changes")
    for ax, control, title in zip(axes, controls, titles):
        for family, label, color in zip(FAMILIES, LABELS, COLORS):
            subset = [row for row in rows if row["family"] == family and row["control"] == control]
            reference = {(row["pair"], row["area"], row["graph_index"]): float(row["mean_unit_count"])
                         for row in subset if row["pulse_count"] == "1"}
            values = []
            for n in (1, 2, 4):
                deltas = [float(row["mean_unit_count"]) - reference[row["pair"], row["area"], row["graph_index"]]
                          for row in subset if row["pulse_count"] == str(n)]
                if len(deltas) != 16:
                    raise AssertionError("Expected four configurations, two areas, two graphs per pulse count")
                values.append(float(np.mean(deltas)))
            ax.plot([1, 2, 4], values, color=color, marker="o", ms=4, lw=1.4, label=label)
        ax.axhline(0, color="#77828b", lw=.7)
        ax.set(title=title, xlabel="Pulses in one trial", xticks=[1, 2, 4])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("Change from one pulse (spikes/unit in 1.1 s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Mechanistic pulse predictions · No matching real multi-pulse data\n"
                 "Fixed fitted parameters · Fold0 · Mean of four configurations, two areas, two graphs",
                 fontsize=11, weight="bold")
    fig.savefig(OUT / "pulse_duration_controls.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
