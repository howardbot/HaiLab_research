"""Plot frozen held-out recovery, variability, and event-coincidence checks."""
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


def metric(folder, table, key, **filters):
    rows = [row for row in read(folder, table)
            if row["pair"] == "all" and all(row[k] == str(v) for k, v in filters.items())]
    if len(rows) != 1:
        raise AssertionError(f"Expected one row for {folder}/{table}: {filters}")
    return float(rows[0][key])


def main():
    colors = ("#263b4b", "#a2aeba", "#187c6d")
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.1), constrained_layout=True)
    intervals = read("refractory_rollout", "interval_diagnostic")
    labels = ("<1", "1–<2", "2–<5", "5–<10", "10–<20")
    for model, label, color in zip(("recording", "latent_parent", "selected"),
                                    ("Recording", "Latent parent", "Selected recovery"), colors):
        values = {row["interval_ms"]: float(row["fraction"]) for row in intervals
                  if row["pair"] == "all" and row["clock"] == "30kHz" and row["model"] == model}
        axes[0].plot(np.arange(5), 100 * np.cumsum([values[k] for k in labels]),
                     marker="o", color=color, lw=1.6, ms=4, label=label)
    axes[0].set(title="A  Short-interval distribution", ylabel="Completed intervals below threshold (%)",
                xticks=np.arange(5), xticklabels=["1", "2", "5", "10", "20"], xlabel="True 30 kHz ISI threshold (ms)",
                ylim=(0, None))
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    short = {row["model"]: 100 * float(row["fraction"]) for row in intervals
             if row["pair"] == "all" and row["clock"] == "30kHz" and row["interval_ms"] == "<1"}
    axes[0].text(.98, .08, f"True ISI <1 ms\nRecorded {short['recording']:.3f}% · Selected {short['selected']:.3f}%",
                 transform=axes[0].transAxes, ha="right", va="bottom", fontsize=8)
    old_fano = metric("latent_rollout", "summary", "simulated_adjusted_fano", model="selected")
    new_fano = metric("refractory_rollout", "summary", "simulated_adjusted_fano", model="selected")
    real_fano = metric("refractory_rollout", "summary", "real_adjusted_fano", model="selected")
    values = [real_fano, old_fano, new_fano]
    axes[1].bar(np.arange(3), values, color=colors, width=.65)
    axes[1].set(title="B  Trial count variability", ylabel="Mean adjusted Fano",
                xticks=np.arange(3), xticklabels=["Recording", "Latent\nparent", "Selected\nrecovery"],
                ylim=(0, max(values) * 1.2))
    for i, value in enumerate(values):
        axes[1].text(i, value, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    old_mae = metric("latent_rollout", "summary", "adjusted_fano_mae", model="selected")
    new_mae = metric("refractory_rollout", "summary", "adjusted_fano_mae", model="selected")
    axes[1].text(.98, .97, f"Unit Fano MAE: {old_mae:.3f} → {new_mae:.3f}",
                 transform=axes[1].transAxes, ha="right", va="top", fontsize=8)
    values = [100 * metric(folder, "event_summary", "event_f1", model="selected", tolerance_ms=5)
              for folder in ("latent_rollout", "refractory_rollout")]
    repeat = 100 * metric("early_initialization", "event_summary", "event_f1",
                           method="real_repeat", tolerance_ms=5)
    axes[2].bar([0, 1], values, color=colors[1:], width=.6)
    axes[2].axhline(repeat, color=colors[0], ls="--", lw=1)
    axes[2].set(title="C  Spike agreement at ±5 ms", ylabel="Event F1 (%)", xticks=[0, 1],
                xticklabels=["Latent\nparent", "Selected\nrecovery"], ylim=(0, max(*values, repeat) * 1.2))
    axes[2].text(.98, .97, f"Real repeat {repeat:.2f}%", transform=axes[2].transAxes,
                 ha="right", va="top", fontsize=8.5)
    for i, value in enumerate(values):
        axes[2].text(i, value, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.tick_params(axis="x", labelsize=8.5)
    fig.suptitle("Observe through 100 ms, then generate future spikes\n"
                 "Held-out 200–500 ms · Four pairs · Training-selected recovery strength",
                 fontsize=12, weight="bold")
    fig.savefig(BASE / "figures/cip_v3a_recovery.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
