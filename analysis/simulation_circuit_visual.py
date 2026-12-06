"""Compare event agreement with population covariance after frozen V11 ablations."""
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simulation_circuit_ablation import BASE, METHODS, OUT, read_csv

LABELS = ("V11", "Cross\nedges\noff", "Gain\ncoupling\noff", "Both\noff", "Private\nonly")


def main():
    metrics = read_csv(OUT / "pair_metrics.csv")
    events = read_csv(OUT / "event_summary.csv")
    repeats = read_csv(BASE / "spike_agreement" / "summary.csv")
    real_repeat = 100 * float(next(r["event_f1"] for r in repeats
                                   if r["pair"] == "all" and r["comparison"] == "real_repeat"
                                   and r["tolerance_ms"] == "5"))
    x = np.arange(len(METHODS))
    colors = ["#197e70", "#96a7b6", "#96a7b6", "#96a7b6", "#d09b52"]
    fig, axes = plt.subplots(1, 3, figsize=(12.1, 4.1), constrained_layout=True)
    for ax, key, title in zip(axes[:2], ("phase_covariance_error", "full_covariance_error"),
                             ("A  Joint early–late covariance", "B  Full 0–500 ms covariance")):
        values = [mean(float(r[key]) for r in metrics if r["method"] == method) for method in METHODS]
        ax.bar(x, values, color=colors, width=.68)
        ax.set(title=title, ylabel="Normalized error · Lower is closer")
    values = [100 * float(next(r["event_f1"] for r in events
                              if r["pair"] == "all" and r["method"] == method and r["tolerance_ms"] == "5"))
              for method in METHODS]
    axes[2].bar(x, values, color=colors, width=.68)
    axes[2].axhline(real_repeat, color="#4c5862", ls="--", lw=1.1)
    axes[2].text(4.45, real_repeat + .35, f"Real repeat {real_repeat:.2f}%", ha="right", va="bottom", fontsize=8.5)
    axes[2].set(title="C  Spike agreement at ±5 ms", ylabel="Event F1 (%)", ylim=(0, 33))
    for ax in axes:
        ax.set_xticks(x, LABELS, fontsize=8.5)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("CIP–V3A on held-out blocks after training mean-rate compensation\n"
                 "Four pairs, four folds and two matched simulated realizations", fontsize=12, weight="bold")
    fig.savefig(BASE / "figures" / "cip_v3a_circuit_ablation.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
