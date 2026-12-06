"""Make a compact comparison of held-out covariance and 5 ms forecasting."""
import csv
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

from paired_area_followup import PAIRS, ROOT

BASE = ROOT / "results/simulation_network"
OUT = BASE / "figures" / "cip_v3a_heldout_brief"


def read(directory, filename):
    with (BASE / directory / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    pairs = ["/".join(names) for names in PAIRS]
    old = read("phase_gain", "pair_metrics.csv")
    new = read("gain_persistence", "pair_metrics.csv")
    simulations = {version: [row for row in rows if row["method"] == version]
                   for version, rows in (("v5", old), ("v6", new), ("v7", new))}
    forecast = [row for row in read("fine_forecast", "summary.csv")
                if row["window"] == "0_to_500ms" and row["model"] == "M5_native_5ms"]
    folds = [row for row in read("fine_forecast", "fold_metrics.csv")
             if row["window"] == "0_to_500ms" and row["model"] == "M5_native_5ms" and row["level"] == "pair"]
    key = "bits_per_spike_vs_split10"
    pooled = next(float(row[key]) for row in forecast if row["level"] == "all")
    positive = sum(float(row[key]) > 0 for row in folds)
    phase_metric = "cross_phase_error"
    full_errors = [mean(float(r["full_covariance_error"]) for r in rows) for rows in simulations.values()]
    ys = np.arange(len(pairs))
    ink, muted, blue, green = "#1b2632", "#526374", "#08749a", "#287b65"

    fig, (cov, pred) = plt.subplots(1, 2, figsize=(10.8, 4.5), sharey=True)
    fig.subplots_adjust(left=.104, right=.956, top=.735, bottom=.335, wspace=.33)
    fig.text(.064, .92, "CIP–V3A on held-out recordings", fontsize=20, weight="bold", color=ink)
    fig.text(.065, .861, "Four recording pairs from one animal  ·  Four block folds per pair",
             fontsize=10.7, color=muted)

    for ax, letter, title in ((cov, "A", "Early–late population covariance"),
                              (pred, "B", "5 ms spike-count forecasts")):
        ax.set_title(f"{letter}   {title}", loc="left", pad=14, fontsize=13, weight="bold", color=ink)
        ax.set_yticks(ys, [f"Pair {i + 1}" for i in ys])
        ax.set_ylim(3.55, -.55)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e3e9ee", lw=.85)
        ax.tick_params(length=0, labelcolor=ink, labelsize=10)
        for spine in ax.spines.values():
            spine.set_visible(False)

    series = [[mean(float(r[phase_metric]) for r in rows if r["pair"] == pair) for pair in pairs]
              for rows in simulations.values()]
    for y, values in zip(ys, zip(*series)):
        cov.hlines(y, min(values), max(values), color="#bbc6d0", linewidth=2, zorder=1)
    for values, label, size, face, edge, marker in (
        (series[0], "V5 constant", 43, "#a0aab4", "#a0aab4", "D"),
        (series[1], "V6 phased", 98, "white", blue, "o"),
        (series[2], "V7 persistence", 32, blue, blue, "o"),
    ):
        cov.scatter(values, ys, s=size, facecolors=face, edgecolors=edge, linewidths=1.4,
                    marker=marker, label=label, zorder=3)
    cov.set_xlim(.24, .505)
    cov.xaxis.set_major_locator(MultipleLocator(.05))
    cov.set_xlabel("Normalized error  ·  Lower is closer", fontsize=10, color=ink, labelpad=9)
    cov.legend(loc="upper left", bbox_to_anchor=(-.022, -.31), ncol=3, frameon=False,
               fontsize=9, handletextpad=.33, columnspacing=.75)

    for y, pair in zip(ys, pairs):
        value = next(float(r[key]) for r in forecast if r["level"] == "pair" and r["pair"] == pair)
        fold_values = [float(r[key]) for r in folds if r["pair"] == pair]
        pred.barh(y, value, color="#cde9e0", height=.57, zorder=2)
        pred.scatter(fold_values, y + np.linspace(-.14, .14, len(fold_values)), s=14,
                     facecolors="white", edgecolors=green, alpha=.75, linewidths=.85, zorder=3)
        pred.scatter(value, y, color=green, s=35, zorder=4)
    pred.axvline(0, color="#9cabb4", linewidth=.9)
    pred.set_xlim(-.001, max(.023, max(float(r[key]) for r in folds) * 1.09))
    pred.xaxis.set_major_locator(MultipleLocator(.01))
    pred.set_xlabel("Held-out Poisson score gain (bit/spike)", fontsize=10, color=ink, labelpad=9)
    pred.text(0, -.36, f"Pooled +{pooled:.4f} bit/spike  ·  {positive}/{len(folds)} folds improved",
              transform=pred.transAxes, fontsize=9.3, weight="bold", color=green, va="top")

    fig.text(.064, .055, "Full-window error, V5 → V6 → V7\n" + " → ".join(f"{error:.3f}" for error in full_errors),
             fontsize=9.3, color=muted, linespacing=1.45)
    fig.text(.584, .055, "Filled dot: pair  ·  Open dot: fold\nNative 5 ms vs split 10 ms, same 5 ms counts",
             fontsize=9.3, color=muted, linespacing=1.45)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=190)
    fig.savefig(OUT.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()
