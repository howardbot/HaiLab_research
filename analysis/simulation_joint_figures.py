"""Render saved real/v2/joint-fit comparisons without additional fitting."""
import argparse
import csv
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/hailab-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from paired_area_followup import ROOT, PAIRS


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/simulation_network/joint_fit")
    args = parser.parse_args()
    directory = args.directory
    fig, axes = plt.subplots(4, 2, figsize=(12, 12), sharex=True, constrained_layout=True)
    for row, pair in enumerate(PAIRS):
        path = directory / ("_".join(pair) + "_pooled_curves.npz")
        with np.load(path) as data:
            times = data["times_s"]
            factor = int(round(.020 / np.median(np.diff(times))))
            display_times = times.reshape(-1, factor).mean(1)
            for area, name in enumerate(pair):
                chosen = data["area"] == area
                ax = axes[row, area]
                for key, label, color, style in [
                    ("real", "Real held-out responses", "black", "-"),
                    ("v2", "Previous temporal model", "#9d9d9d", "--"),
                    ("joint", "Joint calibration", "#057b9e", "-")]:
                    curve = data[key][chosen].mean(0).reshape(-1, factor).mean(1)
                    ax.plot(display_times, curve, label=label, color=color, ls=style, lw=1.5)
                ax.axvline(0, color=".7", lw=.7)
                ax.set(title=f"{name} ({chosen.sum()} recorded unit entries)", ylabel="Hz / unit")
                if row == 0 and area == 0:
                    ax.legend(fontsize=8)
                if row == 3:
                    ax.set_xlabel("Seconds from visual onset")
    fig.suptitle("Matching real spike statistics: four outer export-block folds\nCandidate selection uses training blocks only; connectivity and E/I types remain synthetic", fontsize=12)
    for extension in ["png", "svg"]:
        fig.savefig(directory / ("joint_psth_comparison." + extension), dpi=160)
    plt.close(fig)

    rows = read_rows(directory / "area_metrics.csv")
    methods = sorted({r["method"] for r in rows}, key=lambda x: ("v2" not in x.lower(), x))
    if len(methods) != 2:
        raise ValueError("Expected exactly previous and joint methods")
    files = [name for pair in PAIRS for name in pair]
    specifications = [
        ("psth_rmse_0_500ms_hz", "Population PSTH error", "RMSE (Hz/unit)"),
        ("mean_absolute_log_fano_ratio", "Conditional count-dispersion error", "Mean absolute log ratio"),
        ("unconditional_unit_first_spike_cdf_mae", "First-spike distribution error", "Mean absolute CDF difference")]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, constrained_layout=True)
    for ax, (key, title, ylabel) in zip(axes, specifications):
        for offset, method, color, label in zip([-.16, .16], methods,
                                               ["#aaaaaa", "#057b9e"], ["Previous", "Joint calibration"]):
            values = [[float(r[key]) for r in rows if r["file"] == file and r["method"] == method] for file in files]
            means = np.array([np.mean(value) for value in values])
            ax.bar(np.arange(8) + offset, means, .3, color=color, label=label, alpha=.8)
            for x, value in enumerate(values):
                jitter = np.linspace(-.07, .07, len(value))
                ax.scatter(x + offset + jitter, value, s=8, color="black", alpha=.35)
        ax.set(title=title + " (lower is closer)", ylabel=ylabel)
    axes[0].legend(fontsize=9)
    axes[-1].set_xticks(np.arange(8), files, rotation=25, ha="right")
    fig.suptitle("Real-versus-model discrepancies on outer blocks\nBars: mean across folds/realizations; dots reuse the same recorded dataset", fontsize=12)
    for extension in ["png", "svg"]:
        fig.savefig(directory / ("joint_statistic_errors." + extension), dpi=160)
    plt.close(fig)
    print(directory)


if __name__ == "__main__":
    main()
