"""Plot held-out distribution checks for added latent trial variability."""
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simulation_rollout_distribution import BASE


def read(folder, name):
    import csv
    with (BASE / folder / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    summary = {r["model"]: r for r in read("latent_rollout", "summary") if r["pair"] == "all"}
    diagnostic = read("latent_rollout", "distribution_diagnostic")
    parent = [r for r in diagnostic if r["model"] == "parent"]
    selected = [r for r in diagnostic if r["model"] == "selected"]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.8), constrained_layout=True)
    colors = ("#263b4b", "#a2aeba", "#187c6d")
    labels = ("Recording", "Parent", "Selected\nmodel")
    fano = [float(summary["parent"]["real_adjusted_fano"]),
            float(summary["parent"]["simulated_adjusted_fano"]),
            float(summary["selected"]["simulated_adjusted_fano"])]
    zero = [100 * mean(float(r["recorded_zero_fraction"]) for r in parent),
            100 * mean(float(r["simulated_zero_fraction"]) for r in parent),
            100 * mean(float(r["simulated_zero_fraction"]) for r in selected)]
    for ax, title, ylabel, values in ((axes[0], "A  Trial count variability", "Mean adjusted Fano", fano),
                                     (axes[1], "B  Trials with zero spikes", "Area/fold mean (%)", zero)):
        ax.bar(np.arange(3), values, color=colors, width=.65)
        ax.set(title=title, ylabel=ylabel, xticks=np.arange(3), xticklabels=labels)
        for i, value in enumerate(values):
            ax.text(i, value, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, max(values) * 1.2)
    energy = [float(summary[k]["count_energy_score"]) for k in ("parent", "selected")]
    axes[2].bar([0, 1], energy, color=colors[1:], width=.6)
    axes[2].set(title="C  Count distribution score", ylabel="Energy score · Lower is closer",
                xticks=[0, 1], xticklabels=["Parent", "Selected\nmodel"], ylim=(0, max(energy) * 1.2))
    for i, value in enumerate(energy):
        axes[2].text(i, value, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle("Future spikes generated after a 100 ms observed prefix\n"
                 "Held-out 200–500 ms · Four pairs · Training-selected variance", fontsize=12, weight="bold")
    output = BASE / "figures" / "cip_v3a_latent_variability.png"
    fig.savefig(output, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
