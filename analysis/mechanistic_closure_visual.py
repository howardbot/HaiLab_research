"""Show held-out response shape and baseline closure without hiding failures."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import ROOT, PAIRS

OUT = ROOT / "results/simulation_network/mechanistic_lif_closure"


def read(name):
    with (OUT / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    rows, selection = read("population_curves"), read("selection")
    failed = sum(row["no_eligible_candidate"] == "True" for row in selection)
    model_order = ("previous_recruitment", "rect_EI", "selected")
    labels = ("Previous joint fit", "Closure-first rectangle", "Closure-first selection")
    colors = ("#a5adb3", "#9279b5", "#17816f")
    fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.8), constrained_layout=True)
    for col, names in enumerate(PAIRS):
        pair = "/".join(names)
        for a, area in enumerate(("CIP", "V3A")):
            ax = axes[a, col]
            for model, label, color in zip(model_order, labels, colors):
                take = [row for row in rows if row["pair"] == pair and row["area"] == area and row["model"] == model]
                times = sorted({float(row["time_ms"]) for row in take})
                actual = np.array([np.mean([float(row["recorded_hz"]) for row in take if float(row["time_ms"]) == t]) for t in times])
                sim = np.array([np.mean([float(row["simulated_hz"]) for row in take if float(row["time_ms"]) == t]) for t in times])
                t = np.array(times).reshape(-1, 2).mean(axis=1)
                ax.plot(t, sim.reshape(-1, 2).mean(axis=1), color=color, lw=1.8 if model == "selected" else 1.2, label=label)
                if model == "previous_recruitment":
                    ax.plot(t, actual.reshape(-1, 2).mean(axis=1), color="#21323f", lw=2., label="Recording", zorder=6)
            ax.axvline(0, color="#869098", lw=.6)
            ax.set(title=names[a], xlim=(-100, 500), ylim=(0, None))
            if col == 0:
                ax.set_ylabel(f"{area} rate (Hz/unit)")
            if a == 1:
                ax.set_xlabel("Time from stimulus onset (ms)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.15)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Autonomous networks with baseline held fixed\n"
                 f"Local circuits · Coarse TRAIN targets fitted · {failed}/16 selections flagged", fontsize=12, weight="bold")
    fig.savefig(OUT / "heldout_closure_brief.png", dpi=175)
    plt.close(fig)

    metrics = {row["model"]: row for row in read("independent_validation_summary") if row["pair"] == "all"}
    models = ("previous_recruitment", "rect_EI", "recruitment_EI", "fast_recruitment_EI", "selected")
    bar_labels = ("Previous\njoint fit", "Closure\nrectangle", "Recruitment", "Fast E\nrecruitment", "Training\nselected")
    bar_colors = ("#a5adb3", "#9279b5", "#c19244", "#5e99b6", "#17816f")
    values = [[float(metrics[model]["area_psth_rmse_hz"]) for model in models],
              [np.mean([float(metrics[model][f"{area}_baseline_abs_error_hz"]) for area in ("cip", "v3a")]) for model in models]]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.), constrained_layout=True)
    for ax, ys, title, ylabel in zip(axes, values, ("A  Full response curve", "B  Held-out baseline"),
                                    ("PSTH RMSE (Hz/unit)", "Baseline absolute error (Hz/unit)")):
        ax.bar(np.arange(5), ys, color=bar_colors, width=.65)
        ax.set(title=title, ylabel=ylabel, xticks=np.arange(5), xticklabels=bar_labels, ylim=(0, max(ys) * 1.16))
        for index, y in enumerate(ys):
            ax.text(index, y, f"{y:.2f}", ha="center", va="bottom", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("Same physical networks · Closure-first calibration\n"
                 "All fixed forms retained; mean-rate and shape criteria assessed separately", fontsize=12, weight="bold")
    fig.savefig(OUT / "heldout_closure_errors.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
