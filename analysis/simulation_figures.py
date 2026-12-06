"""Render summaries of the saved, explicitly illustrative network simulations."""
import csv
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/hailab-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from paired_area_followup import PAIRS, ROOT
from two_area_spiking import SCHEDULES, SCENARIOS, write_table


def main():
    directory = ROOT / "results/simulation_network"
    out = directory / "figures"
    out.mkdir(exist_ok=True)
    rows = list(csv.DictReader((directory / "prototype/summary.csv").open()))
    summary = []
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    labels = ["Independent", "Slow offset", "Fast common", "Slow + fast", "Coupled", "All terms"]
    for pair, ax in zip(PAIRS, axes.flat):
        tag = "/".join(pair)
        for x, scenario in enumerate(SCENARIOS):
            take = [r for r in rows if r["pair"] == tag and r["scenario"] == scenario and r["area"].startswith("CIP")]
            a = np.array([float(r["condition_only_population_r"]) for r in take])
            b = np.array([float(r["condition_plus_block_population_r"]) for r in take])
            ax.plot([x - .12, x + .12], [a.mean(), b.mean()], color=".7", lw=1)
            for values, delta, color in [(a, -.12, "#1677aa"), (b, .12, "#d57423")]:
                ax.scatter(np.full(len(values), x + delta), values, s=18, alpha=.7, color=color)
                ax.scatter(x + delta, values.mean(), s=55, marker="_", color="black", zorder=4)
            summary.append(dict(pair=tag, scenario=scenario, n_graph_seeds=len(a),
                                condition_r_mean=float(a.mean()), condition_r_min=float(a.min()), condition_r_max=float(a.max()),
                                condition_block_r_mean=float(b.mean()), condition_block_r_min=float(b.min()),
                                condition_block_r_max=float(b.max())))
        ax.axhline(0, color=".6", lw=.8)
        ax.set(title=tag, ylim=(-.15, .9), ylabel="Population correlation r")
        ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right", fontsize=9)
    axes[0, 0].scatter([], [], color="#1677aa", label="Condition controlled")
    axes[0, 0].scatter([], [], color="#d57423", label="Condition + block controlled")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Illustrative CIP/V3A simulations | dots: 3 graph/spike seeds\nEmpirical baseline offsets are injected; no held-out biological fit", fontsize=12)
    for ext in ["png", "svg"]:
        fig.savefig(out / ("mechanism_comparison." + ext), dpi=160)
    plt.close(fig)
    write_table(out / "mechanism_summary.csv", summary)

    fig, axes = plt.subplots(2, 5, figsize=(15, 5), sharex=True, sharey="row", constrained_layout=True)
    names = ["Reference", "150-ms delay", "250-ms pulse", "100-ms gap", "300-ms gap"]
    for col, (schedule, title) in enumerate(zip(SCHEDULES, names)):
        data = np.load(directory / "timing_demo" / f"CIP_3_V3A_1_both_{schedule}_seed20261109.npz")
        for area, units, row, color in [("CIP_3", np.arange(8), 0, "#1677aa"),
                                        ("V3A_1", np.arange(8, 21), 1, "#d57423")]:
            chosen = np.isin(data["unit"], units)
            edges = np.arange(-.5, 1.5001, .025)
            count, _ = np.histogram(data["time_s"][chosen], edges)
            rate = count / (.025 * 192 * len(units))
            ax = axes[row, col]
            ax.plot((edges[:-1] + edges[1:]) / 2, rate, color=color, lw=1.3)
            for onset, duration in SCHEDULES[schedule]:
                ax.axvspan(onset, onset + duration, color="gray", alpha=.12)
            if col == 0:
                ax.set_ylabel(area + "\nHz / unit")
            if row == 0:
                ax.set_title(title, fontsize=10)
            else:
                ax.set_xlabel("Time (s)")
    fig.suptitle("Synthetic visual timing experiments: CIP_3/V3A_1 | 24 conditions x 8 blocks\nSame circuit and noise seed; pulse response kernel is assumed, not a measured adaptation model", fontsize=11)
    for ext in ["png", "svg"]:
        fig.savefig(out / ("stimulus_timing_comparison." + ext), dpi=160)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
