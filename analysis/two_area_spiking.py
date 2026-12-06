"""Small, delayed E/I point-process network for CIP/V3A hypothesis testing.

This is a generative prototype, NOT a fitted biological circuit or a validated
predictor of real spike times. Cell types, edges and delays are synthetic. The
model uses the number of recorded units, descriptive condition means and baseline
block offsets from the exports. See simulation_network/README.md.

Run: python analysis/two_area_spiking.py --help
Only NumPy, SciPy and Matplotlib are required; no new packages are installed.
"""
import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hailab-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import ROOT, PAIRS, load, rates, design, residual, corr


@dataclass
class Parameters:
    dt_s: float = .001
    start_s: float = -.5
    end_s: float = 1.5
    burn_in_s: float = .25
    inhibitory_fraction: float = .25
    local_probability: float = .35
    local_distance_scale_um: float = 600.
    cross_probability: float = .30
    local_exc_hz: float = 10.
    local_inh_hz: float = -30.
    cross_exc_hz: float = 4.
    local_delay_s: float = .002
    feedforward_delay_s: float = .006
    feedback_delay_s: float = .010
    shared_input_lag_s: float = .006
    synaptic_tau_s: float = .010
    refractory_s: float = .002
    area_private_drive_sd_hz: float = 3.
    common_drive_sd_hz: float = 5.
    drive_tau_s: float = .050
    softplus_scale_hz: float = 2.
    max_hazard_hz: float = 250.
    seed: int = 20261109


SCENARIOS = {  # Shared input has its own lag; it is not an inter-area edge.
    "independent": (False, False, False),
    "slow_offset": (True, False, False),
    "common_fast": (False, True, False),
    "shared_input": (True, True, False),
    "directed_coupling": (False, False, True),
    "both": (True, True, True),
}
SCHEDULES = {
    "reference": [(0., 1.017)],
    "delayed": [(.15, 1.017)],
    "short": [(0., .25)],
    "paired_100ms_gap": [(0., .20), (.30, .20)],
    "paired_300ms_gap": [(0., .20), (.50, .20)],
}


def write_table(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def softplus(x, scale):
    return scale * np.logaddexp(0., np.asarray(x) / scale)


def inverse_softplus(x, scale):
    x = np.maximum(np.asarray(x), 1e-8)
    return x + scale * np.log(-np.expm1(-x / scale))


def synthetic_types(n, fraction, rng):
    """Fixed rounded counts; assignments have NO empirical cell-type meaning."""
    n_inh = int(np.floor(n * fraction + .5))
    is_inhibitory = np.zeros(n, dtype=bool)
    is_inhibitory[rng.permutation(n)[:n_inh]] = True
    return is_inhibitory


def make_weights(area, inhibitory, p, rng, coordinates_um=None):
    """Matrices are target x source. Cross-area projections are excitatory only."""
    n = len(area)
    probability = np.full((n, n), p.local_probability)
    if coordinates_um is not None and p.local_distance_scale_um > 0:
        distance = np.linalg.norm(coordinates_um[:, None] - coordinates_um[None, :], axis=2)
        probability *= np.exp(-distance / p.local_distance_scale_um)
    local = (rng.random((n, n)) < probability) & (area[:, None] == area[None, :])
    np.fill_diagonal(local, False)
    local = local * np.where(inhibitory, p.local_inh_hz, p.local_exc_hz)[None, :]
    cross = (rng.random((n, n)) < p.cross_probability) & (area[:, None] != area[None, :])
    cross[:, inhibitory] = False
    ff = cross * ((area[:, None] == 0) & (area[None, :] == 1)) * p.cross_exc_hz
    fb = cross * ((area[:, None] == 1) & (area[None, :] == 0)) * p.cross_exc_hz
    return np.array([local, ff, fb], dtype=float)


def stimulus_envelope(times, pulses, latency_s, rise_s=.015):
    """Delayed sustained response with a fixed 15-ms rise; pulse offsets decay."""
    out = np.zeros((len(times), len(latency_s)))
    for onset, duration in pulses:
        elapsed = times[:, None] - onset - np.asarray(latency_s)[None, :]
        on = np.maximum(elapsed, 0.)
        off = np.maximum(elapsed - duration, 0.)
        out += -np.expm1(-on / rise_s) + np.expm1(-off / rise_s)
    return out


def prepare_pair(pair_index, p, n_conditions=96):
    """Full-data descriptive anchors; not training/test estimates."""
    an, bn = PAIRS[pair_index]
    sessions = [load(an), load(bn)]  # area 0 CIP; area 1 V3A
    conditions, condition_ids = np.unique(sessions[0]["cond"], axis=0, return_inverse=True)
    assert np.array_equal(sessions[0]["cond"], sessions[1]["cond"])
    rng = np.random.default_rng(p.seed + pair_index * 100)
    chosen = np.sort(rng.choice(len(conditions), n_conditions, replace=False))
    trial_condition = np.tile(chosen, 8)
    blocks = np.repeat(np.arange(8), len(chosen))
    area = np.concatenate([np.full(len(s["labels"]), i) for i, s in enumerate(sessions)])
    labels = [s["name"] + ":" + label for s in sessions for label in s["labels"]]
    # Nominal TT centers; lower-row numbering and axis pitch are assumptions.
    # These are observation-site proxies, NOT localized neuronal somata.
    nominal_map = {8: (0, 0), 7: (300, 0), 6: (0, 300), 5: (300, 300),
                   4: (0, 600), 3: (300, 600), 2: (0, 900), 1: (300, 900)}
    coordinates = np.array([nominal_map[int(label.split("TT")[1].split("_")[0])]
                            for s in sessions for label in s["labels"]])
    base, targets, offsets, refs = [], [], [], []
    for s in sessions:
        baseline, stim = rates(s, 118, -.5, 0), rates(s, 118, 0, .5)
        base.append(baseline.mean(0))
        global_mean = stim.mean(0)
        # Shrink noisy 8--9-repeat condition means toward the unit's grand mean.
        shrink_n = 8.
        targets.append(np.array([(stim[condition_ids == c].sum(0) + shrink_n * global_mean)
                                 / (np.sum(condition_ids == c) + shrink_n) for c in range(96)]))
        raw_group = np.array([int(np.atleast_1d(tr.EID)[
            (np.atleast_1d(tr.EID) >= 2200) & (np.atleast_1d(tr.EID) < 2500)][0])
            for tr in s["trials"]])
        # Each complete group has all conditions; fourth pair's extra rows are
        # averaged within condition before averaging conditions.
        group_mean = np.array([np.mean([baseline[(raw_group == g) & (condition_ids == c)].mean(0)
                                        for c in range(96)], 0) for g in range(2201, 2209)])
        offsets.append(group_mean - group_mean.mean(0))
        refs.append(dict(file=s["name"], n_units=len(s["labels"]), sha256=s["sha256"]))
    base = np.clip(np.concatenate(base), .1, 180.)
    target = np.clip(np.concatenate(targets, axis=1)[trial_condition], .1, 180.)
    slow = np.concatenate(offsets, axis=1)[blocks]
    types = np.concatenate([synthetic_types(len(s["labels"]), p.inhibitory_fraction, rng) for s in sessions])
    return dict(pair=an + "/" + bn, labels=labels, area=area, inhibitory=types,
                base=base, targets=target, slow=slow, blocks=blocks,
                trial_condition=trial_condition, conditions=conditions[trial_condition],
                coordinates_um=coordinates,
                weights=make_weights(area, types, p, rng, coordinates), sources=refs,
                stimulus_latency_s=np.where(area == 0, .052, .046))


def simulate(model, p, scenario="both", schedule="reference", seed=None, response_envelope=None):
    """Binned stochastic point process: P(spike)=1-exp(-hazard*dt).

    Rates are conditional on past spikes; the hard refractory period sets hazard
    to zero. Output times have dt resolution. Independent trials reset state and
    receive a burn-in; block offsets are indexed by export group, not time.
    """
    if scenario not in SCENARIOS or schedule not in SCHEDULES:
        raise ValueError("Unknown scenario or schedule")
    dt = p.dt_s
    if not (0 < dt <= p.refractory_s and 0 <= p.inhibitory_fraction <= 1):
        raise ValueError("Require 0 < dt <= refractory and a fraction in [0,1]")
    if min(p.local_delay_s, p.feedforward_delay_s, p.feedback_delay_s) < dt:
        raise ValueError("Every connection delay must be at least one time step")
    rng = np.random.default_rng(p.seed if seed is None else seed)
    start = p.start_s - p.burn_in_s
    times = start + np.arange(round((p.end_s - start) / dt)) * dt
    keep_start = round(p.burn_in_s / dt)
    ntrial, nunit = model["targets"].shape
    trial_gain = model.get("trial_gain")
    if trial_gain is not None:
        trial_gain = np.asarray(trial_gain, float)
        if trial_gain.shape != (ntrial, nunit) or not np.all(np.isfinite(trial_gain)) or np.any(trial_gain <= 0):
            raise ValueError("Trial gain must be positive finite trial x unit values")
    response_function = stimulus_envelope if response_envelope is None else response_envelope
    env = response_function(times, SCHEDULES[schedule], model["stimulus_latency_s"])
    if env.shape != (len(times), nunit) or not np.all(np.isfinite(env)):
        raise ValueError("Response envelope must be a finite time x unit array")
    # Approximate stationary rate-to-hazard compensation for refractory silence.
    hazard_base = model["base"] / (1 - model["base"] * p.refractory_s)
    hazard_target = model["targets"] / (1 - model["targets"] * p.refractory_s)
    eta0 = inverse_softplus(hazard_base, p.softplus_scale_hz)
    stimulus_gain = inverse_softplus(hazard_target, p.softplus_scale_hz) - eta0
    slow_shared, fast_shared, coupled = SCENARIOS[scenario]
    weights = model["weights"].copy()
    if not coupled:
        weights[1:] = 0.
    delays = np.rint(np.array([p.local_delay_s, p.feedforward_delay_s, p.feedback_delay_s]) / dt).astype(int)
    common_lag = int(round(p.shared_input_lag_s / dt))
    ring_size = max(int(delays.max()), common_lag) + 1
    ring = np.zeros((ring_size, ntrial, nunit), dtype=bool)
    common_ring = np.zeros((ring_size, ntrial))
    syn = np.zeros((3, ntrial, nunit))
    # Center filtered synaptic input at the empirical baseline; approximate only.
    center = np.einsum("kij,j->ki", weights, model["base"]) * p.synaptic_tau_s
    ref_until = np.full((ntrial, nunit), -1, dtype=int)
    independent = rng.normal(size=(ntrial, 2))
    common = rng.normal(size=ntrial)
    rho = np.exp(-dt / p.drive_tau_s)
    decay = np.exp(-dt / p.synaptic_tau_s)
    area = model["area"]
    unit_loading = np.linspace(.75, 1.25, nunit)[None, :]
    spike_times, spike_samples, spike_trials, spike_units = [], [], [], []
    hazard_sum = np.zeros((len(times) - keep_start, nunit))
    saturated = 0
    for t, time in enumerate(times):
        syn *= decay
        for k, delay in enumerate(delays):
            if np.any(weights[k]):
                syn[k] += ring[(t - delay) % ring_size] @ weights[k].T
        independent = rho * independent + np.sqrt(1 - rho * rho) * rng.normal(size=independent.shape)
        common = rho * common + np.sqrt(1 - rho * rho) * rng.normal(size=ntrial)
        common_ring[t % ring_size] = common
        eta = eta0 + env[t] * stimulus_gain + (syn - center[:, None, :]).sum(0)
        eta += p.area_private_drive_sd_hz * independent[:, area]
        if slow_shared:
            eta += model["slow"]
        if fast_shared:
            # Unequal arrival time of the same external input can generate a lag.
            common_pair = np.column_stack([common_ring[(t - common_lag) % ring_size], common])
            eta += p.common_drive_sd_hz * common_pair[:, area] * unit_loading
        hazard = softplus(eta, p.softplus_scale_hz)
        if trial_gain is not None:
            hazard *= trial_gain
        saturated += np.count_nonzero(hazard > p.max_hazard_hz)
        hazard = np.minimum(hazard, p.max_hazard_hz)
        hazard[t <= ref_until] = 0.
        fired = rng.random((ntrial, nunit)) < -np.expm1(-hazard * dt)
        ref_until[fired] = t + max(1, int(np.ceil(p.refractory_s / dt))) - 1
        ring[t % ring_size] = fired
        if t >= keep_start:
            ti, ui = np.nonzero(fired)
            spike_trials.append(ti.astype(np.int32))
            spike_units.append(ui.astype(np.int16))
            spike_times.append(np.full(len(ti), p.start_s + (t - keep_start) * dt, dtype=np.float64))
            spike_samples.append(np.full(len(ti), t - keep_start, dtype=np.int32))
            hazard_sum[t - keep_start] = hazard.mean(0)
    return dict(trial=np.concatenate(spike_trials), unit=np.concatenate(spike_units),
                time_s=np.concatenate(spike_times), sample_index=np.concatenate(spike_samples),
                times_s=p.start_s + np.arange(len(times) - keep_start) * dt,
                mean_conditional_hazard_hz=hazard_sum,
                hazard_cap_fraction=saturated / (len(times) * ntrial * nunit))


def window_mask(result, p, lo, hi):
    """Half-open windows on the simulator's integer grid; avoid float rounding."""
    left, right = [int(round((x - p.start_s) / p.dt_s)) for x in [lo, hi]]
    return (result["sample_index"] >= left) & (result["sample_index"] < right)


def summarize(model, result, p, scenario, schedule, seed):
    ntrial, nunit = model["targets"].shape
    onset = SCHEDULES[schedule][0][0]
    tr, un, tt = result["trial"], result["unit"], result["time_s"]
    bins = np.zeros((ntrial, nunit))
    stim = window_mask(result, p, onset, onset + .5)
    np.add.at(bins, (tr[stim], un[stim]), 2.)
    pop = np.column_stack([bins[:, model["area"] == a].mean(1) for a in [0, 1]])
    d = design(model["conditions"], np.arange(ntrial))
    r_cond = corr(*residual(d, pop).T)
    r_block = corr(*residual(np.column_stack([d, np.eye(8)[model["blocks"]]]), pop).T)
    rows = []
    for a, name in enumerate(model["pair"].split("/")):
        iu = np.flatnonzero(model["area"] == a)
        take = np.isin(un, iu)
        pre = take & window_mask(result, p, onset - .5, onset)
        first = np.full((ntrial, len(iu)), np.inf)
        local_index = np.full(nunit, -1)
        local_index[iu] = np.arange(len(iu))
        fs = take & window_mask(result, p, onset, onset + .2)
        np.minimum.at(first, (tr[fs], local_index[un[fs]]), tt[fs] - onset)
        finite = first[np.isfinite(first)]
        rows.append(dict(pair=model["pair"], scenario=scenario, schedule=schedule, seed=seed,
                         area=name, n_simulated_units=len(iu), n_synthetic_I=int(model["inhibitory"][iu].sum()),
                         n_trials=ntrial, baseline_hz=pre.sum() / (ntrial * len(iu) * .5),
                         stimulus_0_500ms_hz=float(bins[:, iu].mean()),
                         prob_no_spike_0_200ms=float(np.isinf(first).mean()),
                         conditional_first_spike_0_200ms_median_ms=float(np.median(finite) * 1000) if len(finite) else None,
                         condition_only_population_r=r_cond, condition_plus_block_population_r=r_block,
                         hazard_cap_fraction=result["hazard_cap_fraction"]))
    return rows


def save_example(path, model, result, schedule):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, constrained_layout=True)
    for a, name in enumerate(model["pair"].split("/")):
        chosen = np.isin(result["unit"], np.flatnonzero(model["area"] == a)) & (result["trial"] < 8)
        axes[0].scatter(result["time_s"][chosen], result["unit"][chosen] + result["trial"][chosen] * len(model["area"]),
                        s=2, label=name)
        edges = np.arange(-.5, 1.5001, .02)
        take = np.isin(result["unit"], np.flatnonzero(model["area"] == a))
        count, _ = np.histogram(result["time_s"][take], edges)
        rate = count / (.02 * model["targets"].shape[0] * np.sum(model["area"] == a))
        axes[1].plot((edges[:-1] + edges[1:]) / 2, rate, label=name)
    for ax in axes:
        for onset, duration in SCHEDULES[schedule]:
            ax.axvspan(onset, onset + duration, alpha=.10, color="gray")
        ax.legend()
    axes[0].set(ylabel="Synthetic unit + trial offset", title=f'{model["pair"]}: {schedule}; illustrative simulation')
    axes[1].set(xlabel="Seconds relative to reference onset", ylabel="PSTH (Hz/unit)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=int, nargs="+", choices=range(1, 5), default=[1, 2, 3, 4])
    parser.add_argument("--scenario", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--schedule", nargs="+", choices=SCHEDULES, default=["reference"])
    parser.add_argument("--conditions", type=int, default=96, choices=range(1, 97))
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261109])
    parser.add_argument("--inhibitory-fraction", type=float, default=.25)
    parser.add_argument("--dt-ms", type=float, default=1.)
    parser.add_argument("--distance-scale-um", type=float, default=600.,
                        help="Nominal local connection decay length; 0 disables spatial weighting")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/simulation_network/prototype")
    args = parser.parse_args()
    p = Parameters(inhibitory_fraction=args.inhibitory_fraction, dt_s=args.dt_ms / 1000,
                   local_distance_scale_um=args.distance_scale_um)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, types, sources = [], [], []
    for pair in args.pair:
        for seed in args.seeds:
            p.seed = seed
            model = prepare_pair(pair - 1, p, args.conditions)
            sources += model["sources"]
            tag = model["pair"].replace("/", "_")
            for i, label in enumerate(model["labels"]):
                types.append(dict(pair=model["pair"], seed=seed, label=label,
                                  empirical_type="unknown", synthetic_type="I" if model["inhibitory"][i] else "E"))
            np.savez_compressed(args.output_dir / f"{tag}_seed{seed}_network.npz", weights=model["weights"],
                                inhibitory=model["inhibitory"], area=model["area"],
                                nominal_tetrode_centers_um=model["coordinates_um"],
                                labels=np.array(model["labels"]), empirical_baseline_hz=model["base"],
                                empirical_shrunk_condition_hz=model["targets"],
                                injected_baseline_block_offsets_hz=model["slow"],
                                blocks=model["blocks"], conditions=model["conditions"])
            for scenario in args.scenario:
                for schedule in args.schedule:
                    result = simulate(model, p, scenario, schedule, seed=seed + 1000 * pair)
                    stem = f"{tag}_{scenario}_{schedule}_seed{seed}"
                    np.savez_compressed(args.output_dir / (stem + ".npz"), **result)
                    rows += summarize(model, result, p, scenario, schedule, seed)
                    if scenario == "both" or len(args.scenario) == 1:
                        save_example(args.output_dir / (stem + ".png"), model, result, schedule)
                    print(json.dumps(rows[-2:]), flush=True)
    write_table(args.output_dir / "summary.csv", rows)
    write_table(args.output_dir / "synthetic_types.csv", types)
    manifest = dict(date="2026-11-09", model="discrete-time softplus E/I conditional-intensity network",
                    parameters=asdict(p), seeds=args.seeds, pairs=args.pair, scenarios=args.scenario,
                    schedules={k: SCHEDULES[k] for k in args.schedule}, n_conditions=args.conditions,
                    source_files=sources, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    evidence_status="illustrative full-data anchored simulation; NOT held-out real-spike prediction",
                    assumptions=["synthetic cell types, signs, graph, delays, time constants and external drive",
                                 "25% is an adjacent macaque cortical prior, not a V3A/CIP measurement",
                                 "46/52 ms literature population latencies are response-kernel priors, not axonal delays",
                                 "empirical baseline block offsets are injected; reproducing them is not independent evidence",
                                 "small observed population plus external drive, not a complete cortical circuit",
                                 "area-private OU drive is common within each area but independent across areas/trials",
                                 "nominal300um TT grid; lower rows/axis pitch and600um decay are assumptions, not soma locations",
                                 "0--500ms empirical means anchor asymptotic drive; latency and rise mean rates are not exactly fitted",
                                 "pulse responses add linearly; paired-pulse adaptation is NOT fitted or explicitly modeled",
                                 "block order is export order, not verified acquisition chronology",
                                 "all empirical anchors use all trials; no predictive accuracy or causal fit is claimed",
                                 "1-ms bins cannot resolve sub-ms spikes; cap activation is reported"])
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
