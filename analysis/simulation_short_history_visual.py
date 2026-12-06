"""Plot real-versus-simulated short intervals and spike coincidence."""
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simulation_history_homeostasis import BASE, OUT, read_csv

VERSIONS = ("v8", "v9", "v10")
COLORS = ("#a2adba", "#6292b6", "#177b6b")


def main():
    intervals = read_csv(OUT / "isi_counts.csv")
    events = read_csv(OUT / "event_summary.csv")
    actual_events = read_csv(BASE / "spike_agreement" / "summary.csv")
    metrics = read_csv(OUT / "pair_metrics.csv")
    gaps = ("1", "2", "3–4", "5–9")
    x = np.arange(len(gaps))

    fig, (isi, coincidence) = plt.subplots(1, 2, figsize=(10.7, 4.2), constrained_layout=True)
    fig.suptitle("CIP–V3A timing on held-out recording blocks", weight="bold", fontsize=16)
    descriptions = [("v8", "real", "Recording", "#273846"),
                    *[(method, "simulated", method.upper(), color) for method, color in zip(VERSIONS, COLORS)]]
    for i, (method, key, label, color) in enumerate(descriptions):
        values = [row for row in intervals if row["method"] == method]
        total = sum(float(row[key]) for row in values)
        share = [100 * sum(float(row[key]) for row in values if row["age_ms"] == gap) / total for gap in gaps]
        isi.bar(x + .19 * (i - 1.5), share, width=.18, label=label, color=color, zorder=3)
    isi.set(title="A  Time between consecutive spikes", xlabel="Gap on the 1 ms grid (ms)",
            ylabel="Share of all intervals (%)", xticks=x, xticklabels=gaps)
    isi.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)

    real = {int(row["tolerance_ms"]): float(row["event_f1"]) * 100 for row in actual_events
            if row["pair"] == "all" and row["comparison"] == "real_repeat"}
    coincidence.plot(list(real), list(real.values()), "o--", color="#273846", lw=1.6, label="Real repeat")
    for method, color, marker in (("v8", COLORS[0], "s"), ("v10", COLORS[2], "o")):
        points = {int(row["tolerance_ms"]): float(row["event_f1"]) * 100 for row in events
                  if row["pair"] == "all" and row["method"] == method}
        coincidence.plot(list(points), list(points.values()), marker=marker, color=color, lw=1.3,
                         markersize=7 if method == "v8" else 4, label=f"{method.upper()} vs real")
    coincidence.set(title="B  One-to-one matching across trials", xlabel="Allowed time difference (±ms)",
                    ylabel="Spike matching F1 (%)", xticks=list(real))
    coincidence.legend(loc="upper left", frameon=False, fontsize=8)
    for ax in (isi, coincidence):
        ax.grid(axis="y", alpha=.23)
        ax.spines[["top", "right"]].set_visible(False)
    errors = [mean(float(r["full_covariance_error"]) for r in metrics if r["method"] == method)
              for method in VERSIONS]
    isi.text(.01, -.27, "Full-window covariance error, V8 → V9 → V10   " + " → ".join(f"{value:.3f}" for value in errors),
             transform=isi.transAxes, fontsize=8.5, color="#526374")
    path = BASE / "figures" / "cip_v3a_short_history.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
