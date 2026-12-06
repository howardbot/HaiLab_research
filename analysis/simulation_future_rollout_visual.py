"""Plot autonomous future spike-generation checks on the fixed100ms origin."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import ROOT

BASE = ROOT / "results/simulation_network"


def read(folder, filename):
    with (BASE / folder / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    summary = read("stable_rollout", "summary.csv")
    events = read("stable_rollout", "event_summary.csv")
    intervals = read("stable_rollout", "isi_diagnostic.csv")
    reference = read("early_initialization", "event_summary.csv")
    models = ("state_only", "undamped", "selected")
    labels = ("State\ncontrol", "Learned\nundamped", "Learned\nstabilized")
    values = {row["model"]: row for row in summary if row["pair"] == "all"}
    real_repeat = 100 * float(next(row["event_f1"] for row in reference
                                  if row["pair"] == "all" and row["method"] == "real_repeat"
                                  and row["tolerance_ms"] == "5"))
    fig, axes = plt.subplots(1, 3, figsize=(10.9, 3.9), constrained_layout=True)
    colors = ("#9aaab7", "#c79452", "#197e70")
    x = np.arange(len(models))
    axes[0].bar(x, [float(values[m]["count_energy_score"]) for m in models], color=colors, width=.63)
    axes[0].set(title="A  Future count distribution", ylabel="Energy score · Lower is closer")
    interval_share = {row["model"]: 100 * float(row["fraction"]) for row in intervals
                      if row["pair"] == "all" and row["interval_ms"] == "1"}
    axes[1].bar(x, [interval_share[m] for m in ("state_only", "undamped", "stabilized")], color=colors, width=.63)
    actual_share = interval_share["recording"]
    axes[1].axhline(actual_share, color="#273847", ls="--", lw=1)
    axes[1].set(title="B  Short spike intervals", ylabel="Adjacent 1 ms bins · Share of intervals (%)")
    axes[1].text(.98, .97, f"Recording {actual_share:.2f}%", transform=axes[1].transAxes,
                 ha="right", va="top", fontsize=8.5)
    f1 = {row["model"]: 100 * float(row["event_f1"]) for row in events
          if row["pair"] == "all" and row["tolerance_ms"] == "5"}
    axes[2].bar(x, [f1[m] for m in models], color=colors, width=.63)
    axes[2].axhline(real_repeat, color="#273847", ls="--", lw=1)
    axes[2].set(title="C  Spike agreement at ±5 ms", ylabel="Event F1 (%)", ylim=(0, max(27., max(f1.values()) + 3)))
    axes[2].text(.98, .97, f"Real repeat {real_repeat:.2f}%", transform=axes[2].transAxes,
                 ha="right", va="top", fontsize=8.5)
    for ax in axes:
        ax.set_xticks(x, labels, fontsize=9)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Observe through 100 ms, then generate future spikes\n"
                 "Held-out scoring at 200–500 ms · Four pairs and four draws per fold", fontsize=12, weight="bold")
    path = BASE / "figures" / "cip_v3a_autonomous_future.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
