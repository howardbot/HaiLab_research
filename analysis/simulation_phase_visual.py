"""Plot physical intervals, phase distribution, and event agreement."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import ROOT

BASE = ROOT / "results/simulation_network"


def read(folder, name):
    with (BASE / folder / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    colors = ("#263b4b", "#a2aeba", "#187c6d")
    models = ("recording", "recovery_parent", "selected")
    labels = ("Recording", "Recovery parent", "Selected phase")
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 4.1), constrained_layout=True)
    intervals = {row["model"]: row for row in read("phase_rollout", "interval_cdf_summary") if row["pair"] == "all"}
    phases = read("phase_rollout", "phase_diagnostic")
    thresholds = (1, 2, 5, 10, 20)
    for model, label, color in zip(models, labels, colors):
        values = [100 * float(intervals[model][f"cdf_lt_{t}_ms"]) for t in thresholds]
        axes[0].plot(np.arange(5), values, marker="o", color=color, lw=1.6, ms=4, label=label)
        values = sorted((int(row["phase_tick"]), 100 * float(row["fraction"])) for row in phases
                        if row["pair"] == "all" and row["model"] == model)
        axes[1].plot([v[0] for v in values], [v[1] for v in values], color=color, lw=1.4, label=label)
    axes[0].set(title="A  Physical spike intervals", ylabel="Completed intervals below threshold (%)",
                xticks=np.arange(5), xticklabels=[str(t) for t in thresholds],
                xlabel="True 30 kHz ISI threshold (ms)", ylim=(0, None))
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    short = [100 * float(intervals[m]["cdf_lt_1_ms"]) for m in models]
    axes[0].text(.98, .08, f"True ISI <1 ms\nRecorded {short[0]:.4f}% · Selected {short[2]:.4f}%",
                 transform=axes[0].transAxes, ha="right", va="bottom", fontsize=8)
    axes[1].set(title="B  Position within a 1 ms bin", xlabel="Event timestamp modulo 30 (ticks)",
                ylabel="Share of generated / recorded spikes (%)", xticks=[0, 10, 20, 29], ylim=(0, None))
    axes[1].axhline(100 / 30, color="#738493", ls=":", lw=.8)
    values = []
    for folder in ("refractory_rollout", "phase_rollout"):
        rows = [row for row in read(folder, "event_summary") if row["pair"] == "all"
                and row["model"] == "selected" and row["tolerance_ms"] == "5"]
        if len(rows) != 1:
            raise AssertionError("Expected one pooled event-score row")
        values.append(100 * float(rows[0]["event_f1"]))
    axes[2].bar([0, 1], values, color=colors[1:], width=.6)
    repeat = next(100 * float(row["event_f1"]) for row in read("early_initialization", "event_summary")
                  if row["pair"] == "all" and row["method"] == "real_repeat" and row["tolerance_ms"] == "5")
    axes[2].axhline(repeat, color=colors[0], ls="--", lw=1)
    axes[2].set(title="C  Spike agreement at ±5 ms", ylabel="Event F1 (%)", xticks=[0, 1],
                xticklabels=["Recovery\nparent", "Selected\nphase"], ylim=(0, max(*values, repeat) * 1.2))
    axes[2].text(.98, .97, f"Real repeat {repeat:.2f}%", transform=axes[2].transAxes,
                 ha="right", va="top", fontsize=8.5)
    for i, value in enumerate(values):
        axes[2].text(i, value, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.tick_params(axis="x", labelsize=8.5)
    fig.suptitle("Causal event positions learned from training timestamps\n"
                 "Observe through 100 ms · Held-out scoring at 200–500 ms · Four pairs",
                 fontsize=12, weight="bold")
    fig.savefig(BASE / "figures/cip_v3a_phase.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
