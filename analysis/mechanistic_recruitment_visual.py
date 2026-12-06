"""Static scientific comparisons for the frozen local E/I recruitment experiment."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import ROOT, PAIRS

OUT = ROOT / "results/simulation_network/mechanistic_lif_recruitment"


def read(name):
    with (OUT / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    rows = read("population_curves")
    # The matched rectangle is the first fixed form in the protocol and cache.
    forms = list(dict.fromkeys(row["model"] for row in rows if row["model"] not in ("selected", "previous_selected")))
    models = ("previous_selected", forms[0], "selected")
    labels = ("Previous local model", "Matched E/I rectangle", "New training selection")
    colors = ("#a5adb3", "#9279b5", "#17816f")
    fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.8), constrained_layout=True)
    for col, names in enumerate(PAIRS):
        pair = "/".join(names)
        for a, area in enumerate(("CIP", "V3A")):
            ax = axes[a, col]
            for model, label, color in zip(models, labels, colors):
                subset = [row for row in rows if row["pair"] == pair and row["area"] == area and row["model"] == model]
                times = sorted({float(row["time_ms"]) for row in subset})
                actual = np.array([np.mean([float(row["recorded_hz"]) for row in subset if float(row["time_ms"]) == t]) for t in times])
                generated = np.array([np.mean([float(row["simulated_hz"]) for row in subset if float(row["time_ms"]) == t]) for t in times])
                t = np.array(times).reshape(-1, 2).mean(axis=1)
                ax.plot(t, generated.reshape(-1, 2).mean(axis=1), color=color,
                        lw=1.8 if model == "selected" else 1.2, label=label)
                if model == "previous_selected":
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
    fig.suptitle("Autonomous E/I recruitment versus held-out recordings\n"
                 "Local circuits · Coarse windows fitted · 9/16 cases failed training rate checks",
                 fontsize=12, weight="bold")
    fig.savefig(OUT / "heldout_recruitment_brief.png", dpi=175)
    plt.close(fig)

    values = {row["model"]: row for row in read("independent_validation_summary") if row["pair"] == "all"}
    model_order = ["previous_selected", *forms, "selected"]
    bar_labels = ["Previous\nlocal", "Matched\nrectangle", "Recruitment", "Fast E\nrecruitment", "Training\nselected"]
    bar_colors = ["#a5adb3", "#9279b5", "#c19244", "#5e99b6", "#17816f"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.), constrained_layout=True)
    rmse = [float(values[model]["area_psth_rmse_hz"]) for model in model_order]
    peak = [np.mean([float(values[model][f"{area}_peak_abs_error_hz"]) for area in ("cip", "v3a")]) for model in model_order]
    for ax, title, ylabel, ys in ((axes[0], "A  Full response curve", "PSTH RMSE (Hz/unit)", rmse),
                                   (axes[1], "B  Onset peak", "Peak absolute error (Hz/unit)", peak)):
        ax.bar(np.arange(len(model_order)), ys, color=bar_colors, width=.65)
        ax.set(title=title, ylabel=ylabel, xticks=np.arange(len(model_order)), xticklabels=bar_labels,
               ylim=(0, max(ys) * 1.16))
        for index, y in enumerate(ys):
            ax.text(index, y, f"{y:.2f}", ha="center", va="bottom", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Local circuit mechanism comparison · All four recording pairs\n"
                 "Matched new fitting budgets · 9/16 selections use flagged fallback", fontsize=12, weight="bold")
    fig.savefig(OUT / "heldout_recruitment_errors.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
