"""Plot recorded responses against the frozen V10 and fixed slant-shape arm."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

from paired_area_followup import PAIRS
from simulation_slant_timing import BASE, OUT

def main():
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 5.3), sharex=True, constrained_layout=True)
    for pair_index, names in enumerate(PAIRS):
        with np.load(OUT / ("_".join(names) + "_curves.npz")) as curves:
            times = curves["times_s"]
            area = curves["area"]
            for area_index, name in enumerate(names):
                ax = axes[area_index, pair_index]
                for key, label, color, style in (
                    ("real", "Recording", "#263746", "-"),
                    ("v10", "V10", "#abb4bc", "--"),
                    ("slant_shape", "Slant correction", "#177b6b", "-"),
                ):
                    rate = curves[key][:, area == area_index].mean(axis=(0, 1))
                    rate = gaussian_filter1d(rate, .006 / .005, mode="nearest")
                    ax.plot(times * 1000, rate, color=color, ls=style, lw=1.3, label=label)
                ax.set_title(name, fontsize=11)
                ax.set_xlim(0, 500)
                ax.set_ylim(bottom=0)
                ax.grid(axis="y", alpha=.18)
                ax.spines[["top", "right"]].set_visible(False)
                if pair_index == 0:
                    ax.set_ylabel("Rate (Hz/unit)")
                if area_index == 1:
                    ax.set_xlabel("Time from visual onset (ms)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("CIP–V3A responses on held-out recording blocks\n"
                 "Four test folds pooled; all curves have the same 6 ms smoothing", fontsize=13, weight="bold")
    path = BASE / "figures" / "cip_v3a_slant_responses.png"
    fig.savefig(path, dpi=175)
    plt.close(fig)

if __name__ == "__main__":
    main()
