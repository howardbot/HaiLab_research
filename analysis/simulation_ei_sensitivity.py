"""Focused synthetic E/I rounding sensitivity; no spike arrays or plots saved.

Uses all four empirical pairs, four assumed inhibitory fractions, two graph
seeds, 12 conditions repeated in eight balanced blocks, and two scenarios.
This is a simulation sensitivity description, not a fitted biological result.
"""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from two_area_spiking import Parameters, prepare_pair, simulate, summarize, write_table, ROOT, PAIRS, SCHEDULES


FRACTIONS = [.15, .20, .25, .30]
SEEDS = [20261109, 20261110]
SCENARIOS = ["shared_input", "both"]
N_CONDITIONS = 12
OUT = ROOT / "results" / "simulation_network" / "ei_sensitivity"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    simulator = ROOT / "analysis" / "two_area_spiking.py"
    simulator_hash = sha256(simulator)
    summaries, counts, sources = [], [], {}
    reference_conditions = {}
    for pair_index, pair_names in enumerate(PAIRS):
        pair = "/".join(pair_names)
        for fraction in FRACTIONS:
            for seed_index, seed in enumerate(SEEDS):
                p = Parameters(inhibitory_fraction=fraction, seed=seed)
                model = prepare_pair(pair_index, p, n_conditions=N_CONDITIONS)
                sources.update({source["file"]: source["sha256"] for source in model["sources"]})
                key = (pair_index, seed)
                if key in reference_conditions:
                    np.testing.assert_array_equal(model["trial_condition"], reference_conditions[key])
                else:
                    reference_conditions[key] = model["trial_condition"].copy()
                area_counts = {}
                for area_index, name in enumerate(pair_names):
                    take = model["area"] == area_index
                    n = int(take.sum())
                    n_inhibitory = int(model["inhibitory"][take].sum())
                    area_counts[name] = dict(
                        requested_inhibitory_fraction=fraction,
                        n_synthetic_E=n - n_inhibitory,
                        realized_inhibitory_fraction=n_inhibitory / n,
                        realized_excitatory_fraction=(n - n_inhibitory) / n)
                    if seed_index == 0:
                        counts.append(dict(pair=pair, area=name, requested_inhibitory_fraction=fraction,
                                           n_simulated_units=n, n_synthetic_I=n_inhibitory,
                                           n_synthetic_E=n - n_inhibitory,
                                           realized_inhibitory_fraction=n_inhibitory / n,
                                           realized_excitatory_fraction=(n - n_inhibitory) / n))
                spike_seed = seed + 1000 * (pair_index + 1)
                for scenario in SCENARIOS:
                    result = simulate(model, p, scenario=scenario, schedule="reference", seed=spike_seed)
                    rows = summarize(model, result, p, scenario, "reference", seed)
                    for row in rows:
                        row.update(area_counts[row["area"]])
                        row["spike_seed"] = spike_seed
                        summaries.append(row)
                    print(json.dumps({"pair": pair, "requested_I_fraction": fraction,
                                      "graph_seed": seed, "scenario": scenario,
                                      "condition_only_r": rows[0]["condition_only_population_r"],
                                      "condition_plus_block_r": rows[0]["condition_plus_block_population_r"]}),
                          flush=True)
    assert sha256(simulator) == simulator_hash, "Simulator changed during the sensitivity run"
    assert len(summaries) == len(PAIRS) * len(FRACTIONS) * len(SEEDS) * len(SCENARIOS) * 2
    assert all(row["n_trials"] == 96 for row in summaries)
    assert all(np.isfinite(row["baseline_hz"]) and np.isfinite(row["stimulus_0_500ms_hz"])
               for row in summaries)
    write_table(OUT / "summary.csv", summaries)
    write_table(OUT / "rounded_counts.csv", counts)
    manifest = dict(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        wrapper_sha256=sha256(__file__), simulator_sha256=simulator_hash,
        source_sha256=sources, numpy_version=np.__version__,
        requested_inhibitory_fractions=FRACTIONS, graph_seeds=SEEDS,
        pairs=["/".join(pair) for pair in PAIRS], scenarios=SCENARIOS,
        schedule={"reference": SCHEDULES["reference"]}, n_conditions=N_CONDITIONS,
        n_balanced_blocks=8, n_trials_per_run=96, n_simulation_runs=len(summaries) // 2,
        rounding_rule="n_I=floor(n_units*requested_fraction+0.5), separately in each area",
        spike_seed_rule="graph_seed+1000*(one_based_pair_index)",
        fixed_within_graph_seed=["selected stimulus conditions", "synthetic type permutation order",
                                 "local/cross Bernoulli edge draws", "spike/random drive seed"],
        changing_with_fraction=["rounded inhibitory count and nested type assignment",
                                "signs of affected local outgoing weights",
                                "cross-area outgoing edges excluded for synthetic inhibitory units",
                                "spiking dynamics and observations"],
        default_parameters_except_fraction_and_seed=asdict(Parameters()),
        summary_row_count=len(summaries), rounded_counts_row_count=len(counts),
        evidence_status="illustrative synthetic E/I sensitivity; not a biological fit, held-out test, or cell-type inference",
        limitations=["Small observed populations make requested fractions discrete and sometimes identical",
                     "Only two graph/type assignments; ranges mix graph and spike stochasticity",
                     "Only 12 of 96 stimulus conditions, selected by seed; not a full-condition fit",
                     "Empirical baseline block offsets are injected, not independently predicted",
                     "E/I identities, weights, delays and drives remain assumed",
                     "Raw rates and correlation changes do not validate physiological parameters"],
        checks={"same_conditions_within_seed_across_fractions": True,
                "simulator_unchanged_during_run": True, "all_runs_96_trials": True,
                "finite_area_rates": True})
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output_dir": str(OUT), "n_runs": len(summaries) // 2,
                      "summary_rows": len(summaries), "rounded_count_rows": len(counts)}))


if __name__ == "__main__":
    main()
