"""Compare held-out real population responses with all six LIF architectures."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import PAIRS, ROOT

OUT = ROOT / "results/simulation_network/mechanistic_lif_fit"
FAMILIES = ("local_only", "shared_only", "feedforward", "feedback", "reciprocal", "reciprocal_shared")
LABELS = ("Local E/I", "Shared input", "V3A → CIP", "CIP → V3A", "Bidirectional", "Bidirectional + shared")
COLORS = ("#8d99a5", "#c6813e", "#287c8e", "#7967a8", "#b55d71", "#3e8d67")


def read(name):
    with (OUT / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    curves = read("population_curves")
    lags = read("residual_lag")
    fig, axes = plt.subplots(2, 4, figsize=(12.7, 6.1), constrained_layout=True)
    for col, names in enumerate(PAIRS):
        pair = "/".join(names)
        for row, area in enumerate(("CIP", "V3A")):
            ax = axes[row, col]
            for family, label, color in zip(FAMILIES, LABELS, COLORS):
                rows = [r for r in curves if r["pair"] == pair and r["family"] == family and r["area"] == area]
                t = sorted(set(float(r["time_ms"]) for r in rows))
                real = np.array([np.mean([float(r["recorded_hz"]) for r in rows if float(r["time_ms"]) == time]) for time in t])
                simulated = np.array([np.mean([float(r["simulated_hz"]) for r in rows if float(r["time_ms"]) == time]) for time in t])
                # Same10ms display bins for all real and generated curves.
                shown_t = np.asarray(t).reshape(-1, 2).mean(axis=1)
                ax.plot(shown_t, simulated.reshape(-1, 2).mean(axis=1), color=color, lw=1.1, label=label)
                if family == FAMILIES[0]:
                    ax.plot(shown_t, real.reshape(-1, 2).mean(axis=1), color="#202f3b", lw=2.2,
                            label="Recording", zorder=10)
            ax.axvline(0, color="#77828b", lw=.7)
            ax.axvline(50, color="#77828b", lw=.7, ls=":")
            ax.set(title=names[row], xlim=(-100, 500), ylim=(0, None))
            if col == 0:
                ax.set_ylabel(f"{area} population rate (Hz/unit)")
            if row == 1:
                ax.set_xlabel("Time from stimulus onset (ms)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Autonomous conductance-LIF networks versus held-out recordings\n"
                 "All six structures · Two new graphs per fold · Same physical fitting budget", fontsize=12, weight="bold")
    fig.savefig(OUT / "heldout_population_curves.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(12.7, 3.8), constrained_layout=True)
    for ax, names in zip(axes, PAIRS):
        pair = "/".join(names)
        for family, label, color in zip(FAMILIES, LABELS, COLORS):
            rows = [r for r in lags if r["pair"] == pair and r["family"] == family]
            t = sorted(set(int(r["lag_ms"]) for r in rows))
            real = [np.mean([float(r["recorded"]) for r in rows if int(r["lag_ms"]) == time]) for time in t]
            simulated = [np.mean([float(r["simulated"]) for r in rows if int(r["lag_ms"]) == time]) for time in t]
            ax.plot(t, simulated, color=color, lw=1.1, label=label)
            if family == FAMILIES[0]:
                ax.plot(t, real, color="#202f3b", lw=2.2, label="Recording", zorder=10)
        ax.axvline(0, color="#77828b", lw=.7)
        ax.axhline(0, color="#77828b", lw=.7)
        ax.set(title=pair, xlabel="V3A time − CIP time (ms)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("Residual cross-correlation")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Cross-area timing was not used for fitting or candidate selection\n"
                 "Condition + group removed · 5 ms bins · Negative lag: V3A leads", fontsize=12, weight="bold")
    fig.savefig(OUT / "heldout_residual_lag.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
