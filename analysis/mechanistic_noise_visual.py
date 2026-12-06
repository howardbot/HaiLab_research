"""Matched mechanism comparison without selecting on the plotted outcomes."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import ROOT, PAIRS

OUT = ROOT / "results/simulation_network/mechanistic_lif_noise"
MODELS = ("previous_combined", "recruitment_EI", "recruitment_b25", "recruitment_b25_noise2", "recruitment_b25_noise4", "selected")
LABELS = ("Previous\nselection", "Recruitment\nb = 0", "b = 25\nnoise x1", "b = 25\nnoise x2", "b = 25\nnoise x4", "TRAIN\nselection")
COLORS = ("#a5adb3", "#9279b5", "#c19244", "#5e99b6", "#307066", "#17816f")


def read(name):
    with (OUT / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    rows, selection = read("population_curves"), read("selection")
    failed = sum(row["no_eligible_candidate"] == "True" for row in selection)
    order = ("previous_combined", "recruitment_b25", "selected")
    labels = ("Previous selection", "Adaptation b = 25, original noise", "New TRAIN selection")
    colors = (COLORS[0], COLORS[2], COLORS[-1])
    fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.8), constrained_layout=True)
    for col, names in enumerate(PAIRS):
        pair = "/".join(names)
        for a, area in enumerate(("CIP", "V3A")):
            ax = axes[a, col]
            for model, label, color in zip(order, labels, colors):
                take = [r for r in rows if r["pair"] == pair and r["area"] == area and r["model"] == model]
                times = sorted({float(r["time_ms"]) for r in take})
                actual = np.array([np.mean([float(r["recorded_hz"]) for r in take if float(r["time_ms"]) == t]) for t in times])
                sim = np.array([np.mean([float(r["simulated_hz"]) for r in take if float(r["time_ms"]) == t]) for t in times])
                t = np.array(times).reshape(-1, 2).mean(axis=1)
                ax.plot(t, sim.reshape(-1, 2).mean(axis=1), color=color, lw=1.8 if model == "selected" else 1.2, label=label)
                if model == order[0]:
                    ax.plot(t, actual.reshape(-1, 2).mean(axis=1), color="#21323f", lw=2., label="Recording", zorder=6)
            ax.axvline(0, color="#869098", lw=.6)
            ax.set(title=names[a], xlim=(-100, 500), ylim=(0, None))
            if col == 0:
                ax.set_ylabel(f"{area} rate (Hz/unit)")
            if a == 1:
                ax.set_xlabel("Time from stimulus onset (ms)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Autonomous spikes: adaptation + stronger background fluctuations\n"
                 f"Four recorded pairs · All units retained · {failed}/16 selections flagged", fontsize=12, weight="bold")
    fig.savefig(OUT / "heldout_noise_brief.png", dpi=175)
    plt.close(fig)

    metrics = {r["model"]: r for r in read("independent_validation_summary") if r["pair"] == "all"}
    main_metrics = {r["model"]: r for r in read("summary") if r["pair"] == "all"}
    with (ROOT / "results/simulation_network/mechanistic_lif_combined/summary.csv").open(newline="") as f:
        main_metrics["previous_combined"] = next(r for r in csv.DictReader(f) if r["pair"] == "all" and r["model"] == "selected")
    values = [[float(metrics[m]["area_psth_rmse_hz"]) for m in MODELS],
              [float(main_metrics[m]["fano_distribution_w1"]) for m in MODELS]]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
    for ax, ys, title, ylabel in zip(axes, values, ("A  Full response curve", "B  Spike-count variability"),
                                    ("PSTH RMSE (Hz/unit)", "Fano distribution distance (W1)")):
        ax.bar(np.arange(len(MODELS)), ys, color=COLORS, width=.65)
        ax.set(title=title, ylabel=ylabel, xticks=np.arange(len(MODELS)), xticklabels=LABELS, ylim=(0, max(ys) * 1.16))
        for index, y in enumerate(ys):
            ax.text(index, y, f"{y:.2f}", ha="center", va="bottom", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("Fixed mechanisms and TRAIN-only selection\n"
                 "Errors computed per graph before averaging; previously explored outer folds", fontsize=12, weight="bold")
    fig.savefig(OUT / "heldout_noise_errors.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
