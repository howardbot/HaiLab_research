"""Compare autonomous LIF adaptation states with held-out real responses."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import PAIRS, ROOT

OUT = ROOT / "results/simulation_network/mechanistic_lif_adaptation"
MODELS = ("rectangle", "input_depression_u1", "input_depression_u4", "intrinsic_b10", "intrinsic_b25", "selected")
LABELS = ("Rectangle control", "Input depression u=1", "Input depression u=4",
          "Aftercurrent b=10 pA", "Aftercurrent b=25 pA", "Training-selected dynamics")
COLORS = ("#a3adb6", "#bf833d", "#b49a50", "#9b72ad", "#b35d7e", "#197c6c")


def read(name):
    with (OUT / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    rows = read("population_curves")
    fig, axes = plt.subplots(2, 4, figsize=(12.7, 6.2), constrained_layout=True)
    for col, names in enumerate(PAIRS):
        pair = "/".join(names)
        for a, area in enumerate(("CIP", "V3A")):
            ax = axes[a, col]
            for model, label, color in zip(MODELS, LABELS, COLORS):
                subset = [row for row in rows if row["pair"] == pair and row["area"] == area and row["model"] == model]
                times = sorted({float(row["time_ms"]) for row in subset})
                actual = np.array([np.mean([float(row["recorded_hz"]) for row in subset if float(row["time_ms"]) == time]) for time in times])
                generated = np.array([np.mean([float(row["simulated_hz"]) for row in subset if float(row["time_ms"]) == time]) for time in times])
                display_times = np.array(times).reshape(-1, 2).mean(axis=1)
                ax.plot(display_times, generated.reshape(-1, 2).mean(axis=1), color=color,
                        lw=1.9 if model == "selected" else 1.0, label=label,
                        zorder=8 if model == "selected" else 2)
                if model == "rectangle":
                    ax.plot(display_times, actual.reshape(-1, 2).mean(axis=1), color="#20323e", lw=2.2,
                            label="Recording", zorder=10)
            ax.axvline(0, color="#7d878e", lw=.6)
            ax.axvline(50, color="#7d878e", lw=.6, ls=":")
            ax.set(title=names[a], xlim=(-100, 500), ylim=(0, None))
            if col == 0:
                ax.set_ylabel(f"{area} population rate (Hz/unit)")
            if a == 1:
                ax.set_xlabel("Time from stimulus onset (ms)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Input depression and spike-triggered adaptation in autonomous LIF networks\n"
                 "Held-out responses · Mean across all six architectures · Same 10 ms display bins",
                 fontsize=12, weight="bold")
    fig.savefig(OUT / "heldout_adaptation_curves.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(11.8, 5.5), constrained_layout=True)
    for col, names in enumerate(PAIRS):
        pair = "/".join(names)
        for a, area in enumerate(("CIP", "V3A")):
            ax = axes[a, col]
            for model, label, color in (("rectangle", "Rectangle control", "#a3adb6"),
                                         ("selected", "Training-selected dynamics", "#197c6c")):
                subset = [row for row in rows if row["pair"] == pair and row["area"] == area and row["model"] == model]
                times = sorted({float(row["time_ms"]) for row in subset})
                actual = np.array([np.mean([float(row["recorded_hz"]) for row in subset if float(row["time_ms"]) == time]) for time in times])
                generated = np.array([np.mean([float(row["simulated_hz"]) for row in subset if float(row["time_ms"]) == time]) for time in times])
                x = np.array(times).reshape(-1, 2).mean(axis=1)
                ax.plot(x, generated.reshape(-1, 2).mean(axis=1), color=color, lw=1.7, label=label)
                if model == "rectangle":
                    ax.plot(x, actual.reshape(-1, 2).mean(axis=1), color="#20323e", lw=2., label="Recording", zorder=5)
            ax.axvline(0, color="#7d878e", lw=.6)
            ax.set(title=names[a], xlim=(-100, 500), ylim=(0, None))
            if col == 0:
                ax.set_ylabel(f"{area} rate (Hz/unit)")
            if a == 1:
                ax.set_xlabel("Time from stimulus onset (ms)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Autonomous LIF networks versus held-out recordings\n"
                 "Four recording pairs · Mean across six architectures · 10 ms bins", fontsize=12, weight="bold")
    fig.savefig(OUT / "heldout_adaptation_brief.png", dpi=175)
    plt.close(fig)

    metrics = [row for row in read("independent_validation_summary") if row["pair"] == "all"]
    values = {row["model"]: row for row in metrics}
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)
    x = np.arange(len(MODELS))
    rmse = [float(values[model]["area_psth_rmse_hz"]) for model in MODELS]
    peak = [np.mean([float(values[model][f"{area}_peak_abs_error_hz"]) for area in ("cip", "v3a")]) for model in MODELS]
    labels = ("Rectangle", "Input\nu=1", "Input\nu=4", "Aftercurrent\nb=10", "Aftercurrent\nb=25", "Training\nselected")
    for ax, title, ylabel, y in ((axes[0], "A  Full response curve", "Population PSTH RMSE (Hz/unit)", rmse),
                                 (axes[1], "B  Onset peak", "Peak absolute error (Hz/unit)", peak)):
        ax.bar(x, y, color=COLORS, width=.65)
        ax.set(title=title, ylabel=ylabel, xticks=x, xticklabels=labels, ylim=(0, max(y) * 1.18))
        for i, v in enumerate(y):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.15)
    fig.suptitle("Held-out response errors · Matched fitting budget\n"
                 "Training selection used coarse early–late contrasts", fontsize=12, weight="bold")
    fig.savefig(OUT / "heldout_adaptation_errors.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
