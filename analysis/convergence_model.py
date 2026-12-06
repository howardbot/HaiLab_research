"""One two-area conductance LIF model for the convergence loop, with a recording layer.

Layers (simulation_network/convergence_protocol_zh.md):
1. Network: per area E/I conductance LIF neurons (physics as in mechanistic_lif.py).
   Each recorded unit owns k member E neurons; hidden E and I neurons complete the circuit.
   Visual drive = per-neuron amplitude x shrunk condition tuning x area kernel K(t).
2. Shared variability: session (block) offset current per area, trial-level gain and
   additive latents per area (correlated across areas), and fast shared OU inputs
   within each area and across both areas.
3. Recording: a unit's spikes are the union of its members' spikes, plus shared
   electrical events on both probes, then a detector lockout. Only this layer
   produces measurement features; it is not part of any structure comparison.
Spike times are relative to EID 118, in seconds, matching convergence_metrics.
"""
from dataclasses import dataclass, field, replace
import numpy as np

DT = 2.5e-4
START, WARM, END = -.35, -.25, 1.
C_PF, GL_NS, EL, VTH, VRESET, EE, EI = 200., 10., -65., -50., -65., 0., -80.
TAU_E, TAU_I, T_REF = .005, .010, .002
LOCAL_DELAY, CROSS_DELAY = .001, .005


@dataclass
class Params:
    # visual kernel per area: latency, rise, transient decay, sustained fraction
    latency: tuple = (.05, .045)
    tau_rise: tuple = (.01, .01)
    tau_decay: tuple = (.06, .06)
    sustained: tuple = (.5, .5)
    # private OU noise (pA), per area; time constant shared
    sigma_private: tuple = (60., 60.)
    tau_private: float = .005
    # fraction of private-noise variance shared by the member neurons of one recorded unit
    # (nearby neurons on one tetrode share fast input), per area; total variance unchanged
    member_shared: tuple = (0., 0.)
    # time constant of that unit-shared noise; 0 means the same as tau_private. A slower value
    # spreads clustered spikes over several ms and makes single-neuron units bursty.
    tau_unit: float = 0.
    # post-spike reset voltage per area (mV); -65 is rest. A reset nearer threshold (weaker
    # after-hyperpolarization) shortens recovery and allows short gaps, as in bursting cells.
    v_reset: tuple = (VRESET, VRESET)
    # fast shared OU inputs (pA): within each area, and common to both areas
    sigma_area: tuple = (0., 0.)
    sigma_cross: float = 0.
    tau_shared: float = .02
    # trial-level latents: gain sd, additive sd (pA), cross-area correlation
    trial_gain: tuple = (0., 0.)
    trial_add: tuple = (0., 0.)
    trial_rho: float = 0.
    # trial-level fluctuations private to each recorded unit (shared by its member neurons;
    # each hidden neuron has its own): gain sd and additive sd (pA), per area
    trial_gain_unit: tuple = (0., 0.)
    trial_add_unit: tuple = (0., 0.)
    # session offset: pA per Hz of the measured slow path
    block_scale: tuple = (0., 0.)
    # local circuit
    p_local: float = .2
    w_ee: float = .5
    w_ei: float = 1.
    w_ie: float = 2.
    w_ii: float = 2.
    hidden_e: int = 8
    inh_fraction: float = .25
    # cross-area synapses (E -> E/I), per direction; 0 disables
    p_cross: float = .1
    cross_delay: float = CROSS_DELAY   # s, conduction plus synaptic delay of cross-area synapses
    w_ff: float = 0.      # CIP -> V3A  (labels only; direction tested later)
    w_fb: float = 0.      # V3A -> CIP
    # recording layer
    use_members: bool = False
    lockout: float = 0.
    artifact_rate: float = 0.
    artifact_p: float = .25
    artifact_jitter: float = 7e-5
    # flexible drive (R4): 'kernel' uses the parametric kernel above; 'basis' uses per-area
    # basis weights (pA): tuned bumps after onset plus untuned bumps before onset, while each
    # neuron's 'visual' current becomes a sustained level from its area's latency onward.
    drive_mode: str = 'kernel'
    basis_w: tuple = ()


# Gaussian bumps: two before onset (untuned fixation drive), dense near the onset peak, wider later.
BASIS_CENTERS = np.array([-.2, -.1, 0., .03, .045, .06, .075, .09, .11, .135, .17, .22, .3, .4, .52, .66, .82, 1.])
BASIS_SD = np.r_[.06, .06, np.maximum(.6 * np.diff(BASIS_CENTERS[2:], append=1.18), .008)]
UNTUNED = BASIS_CENTERS < 0


def basis(times):
    """Bumps x time, peak 1."""
    return np.exp(-.5 * ((np.asarray(times)[None, :] - BASIS_CENTERS[:, None]) / BASIS_SD[:, None]) ** 2)


def onset_step(p, times):
    """Sustained-drive envelope per area: 10 ms rise from each area's latency."""
    out = np.zeros((len(times), 2), np.float32)
    for a in (0, 1):
        t = times - p.latency[a]
        out[t > 0, a] = 1 - np.exp(-t[t > 0] / .01)
    return out


def basis_drive(p, times):
    """(tuned, untuned) drive in pA, each time x area."""
    w = np.zeros((2, len(BASIS_CENTERS))) if not p.basis_w else np.asarray(p.basis_w, float).reshape(2, -1)
    b = basis(times)
    tuned = (w * ~UNTUNED[None, :]) @ b
    untuned = (w * UNTUNED[None, :]) @ b
    return tuned.T.astype(np.float32), untuned.T.astype(np.float32)


@dataclass
class Design:
    """Fixed, data-derived description of one recording pair (training half only)."""
    area: np.ndarray            # recorded unit -> area
    k: np.ndarray               # members per unit when use_members
    tuning: np.ndarray          # units x conditions, mean 1
    base_rate: np.ndarray       # Hz, -250..0 ms
    stim_rate: np.ndarray       # Hz, 0..500 ms
    block_path: np.ndarray      # 2 x 9 (index 1..8), Hz deviation of area population rate
    extra: dict = field(default_factory=dict)


def build(design, p, seed):
    """Neurons, membership, connectivity. Returns a dict of arrays."""
    rng = np.random.default_rng(seed)
    k = design.k if p.use_members else np.ones_like(design.k)
    area, unit, inh = [], [], []
    for a in (0, 1):
        units = np.flatnonzero(design.area == a)
        for r in units:
            area += [a] * k[r]; unit += [r] * k[r]; inh += [False] * k[r]
        n_e = int(k[units].sum()) + p.hidden_e
        n_i = int(np.floor(n_e * p.inh_fraction / (1 - p.inh_fraction) + .5))
        area += [a] * (p.hidden_e + n_i); unit += [-1] * (p.hidden_e + n_i)
        inh += [False] * p.hidden_e + [True] * n_i
    area, unit, inh = np.array(area), np.array(unit), np.array(inh)
    n = len(area)
    same = area[:, None] == area[None, :]
    local = (rng.random((n, n)) < p.p_local) & same
    np.fill_diagonal(local, False)
    w_exc = np.where(local & ~inh[None, :], np.where(inh[:, None], p.w_ei, p.w_ee), 0.)
    w_inh = np.where(local & inh[None, :], np.where(inh[:, None], p.w_ii, p.w_ie), 0.)
    cross = (rng.random((n, n)) < p.p_cross) & ~same & ~inh[None, :]
    w_cross = np.where(cross & (area[None, :] == 0), p.w_ff, 0.) + np.where(cross & (area[None, :] == 1), p.w_fb, 0.)
    return dict(area=area, unit=unit, inh=inh, w_exc=w_exc.astype(np.float32), w_inh=w_inh.astype(np.float32),
                w_cross=w_cross.astype(np.float32), k=k)


def kernel(p, times):
    out = np.zeros((len(times), 2), np.float32)
    for a in (0, 1):
        t = times - p.latency[a]
        on = t > 0
        out[on, a] = (1 - np.exp(-t[on] / p.tau_rise[a])) * (p.sustained[a] + (1 - p.sustained[a]) * np.exp(-t[on] / p.tau_decay[a]))
    return out


def simulate(design, p, net, currents, cond, block, seed):
    """Run trials (cond, block arrays); currents = dict(base=..., visual=...) per neuron (pA).

    Returns spikes[trial][recorded unit] after the recording layer, plus per-neuron
    spike counts in the baseline and stimulus windows for calibration.
    """
    rng = np.random.default_rng(seed)
    area, unit, inh = net['area'], net['unit'], net['inh']
    n_tr, n = len(cond), len(area)
    steps = round((END - START) / DT)
    times = START + np.arange(steps) * DT
    if p.drive_mode == 'basis':
        K = onset_step(p, times)
        tuned_drive, untuned_drive = basis_drive(p, times)
    else:
        K = kernel(p, times)
        tuned_drive = untuned_drive = np.zeros((steps, 2), np.float32)
    tune = np.where(unit[None, :] >= 0, design.tuning[np.maximum(unit, 0)][:, cond].T, 1.)
    # trial latents
    z = rng.multivariate_normal([0, 0], [[1, p.trial_rho], [p.trial_rho, 1]], size=n_tr)
    za = rng.multivariate_normal([0, 0], [[1, p.trial_rho], [p.trial_rho, 1]], size=n_tr)
    group = np.where(unit >= 0, unit, len(design.area) + np.arange(n))
    eta_g = rng.standard_normal((n_tr, group.max() + 1))[:, group]
    eta_a = rng.standard_normal((n_tr, group.max() + 1))[:, group]
    # Per-unit calibration (R8) may override the per-area unit-gain sd and member synchrony
    # with per-neuron values stored alongside the currents.
    unit_gain_sd = currents['gain_unit'] if 'gain_unit' in currents else np.array(p.trial_gain_unit)[area]
    gain = np.maximum(0., 1 + np.array(p.trial_gain)[area][None, :] * z[:, area]
                      + np.asarray(unit_gain_sd)[None, :] * eta_g)
    add = (np.array(p.trial_add)[area][None, :] * za[:, area]
           + np.array(p.trial_add_unit)[area][None, :] * eta_a)
    offset = np.array(p.block_scale)[area][None, :] * design.block_path[area][:, block].T
    base = (currents['base'][None, :] + add + offset).astype(np.float32)
    vis = (currents['visual'][None, :] * tune * gain).astype(np.float32)
    shape_gain = (tune * gain).astype(np.float32)
    k_area = K[:, area]
    tuned_area, untuned_area = tuned_drive[:, area], untuned_drive[:, area]
    use_basis = p.drive_mode == 'basis'
    sp = np.array(p.sigma_private, np.float32)[area]
    sa = np.array(p.sigma_area, np.float32)
    rho_p, rho_s = np.exp(-DT / p.tau_private), np.exp(-DT / p.tau_shared)
    rho_u = np.exp(-DT / (p.tau_unit if p.tau_unit > 0 else p.tau_private))
    inn_u = np.sqrt(1 - rho_u ** 2)
    inn_p, inn_s = np.sqrt(1 - rho_p ** 2), np.sqrt(1 - rho_s ** 2)
    x_p = rng.standard_normal((n_tr, n), np.float32)
    sync = currents['sync'] if 'sync' in currents else np.array(p.member_shared, np.float32)[area]
    share = np.where(unit >= 0, sync, 0.).astype(np.float32)
    use_member_noise = bool(share.any())
    w_own, w_unit = np.sqrt(1 - share).astype(np.float32), np.sqrt(share).astype(np.float32)
    unit_idx = np.maximum(unit, 0)
    x_u = rng.standard_normal((n_tr, len(design.area)), np.float32) if use_member_noise else None
    x_a = rng.standard_normal((n_tr, 2), np.float32)
    x_c = rng.standard_normal((n_tr, 1), np.float32)
    v = np.full((n_tr, n), EL, np.float32) + rng.uniform(0, 10, (n_tr, n)).astype(np.float32)
    ge = np.zeros((n_tr, n), np.float32)
    gi = np.zeros_like(ge)
    ref = np.zeros((n_tr, n), np.int32)
    d_loc, d_x = round(LOCAL_DELAY / DT), max(round(p.cross_delay / DT), round(LOCAL_DELAY / DT))
    ring = np.zeros((d_x + 1, n_tr, n), np.float32)
    w_exc_t, w_inh_t, w_x_t = net['w_exc'].T, net['w_inh'].T, net['w_cross'].T
    use_x = bool(np.any(w_x_t))
    de, di = np.float32(np.exp(-DT / TAU_E)), np.float32(np.exp(-DT / TAU_I))
    rec_tr, rec_n, rec_t = [], [], []
    ref_steps = round(T_REF / DT)
    reset_n = np.broadcast_to(np.array(p.v_reset, np.float32)[area], (n_tr, n))
    for s in range(steps):
        loc = ring[(s - d_loc) % (d_x + 1)]
        ge = ge * de + loc @ w_exc_t
        gi = gi * di + loc @ w_inh_t
        if use_x:
            ge += ring[(s - d_x) % (d_x + 1)] @ w_x_t
        x_p = rho_p * x_p + inn_p * rng.standard_normal((n_tr, n), np.float32)
        x_a = rho_s * x_a + inn_s * rng.standard_normal((n_tr, 2), np.float32)
        x_c = rho_s * x_c + inn_s * rng.standard_normal((n_tr, 1), np.float32)
        if use_member_noise:
            x_u = rho_u * x_u + inn_u * rng.standard_normal(x_u.shape, np.float32)
            private_noise = w_own * x_p + w_unit * x_u[:, unit_idx]
        else:
            private_noise = x_p
        current = base + vis * k_area[s] + sp * private_noise + sa[area] * x_a[:, area] + np.float32(p.sigma_cross) * x_c
        if use_basis:
            current = current + shape_gain * tuned_area[s] + untuned_area[s]
        # pA / pF = V/s, so dV in mV is DT * 1000 * net current / C.
        v = v + np.float32(DT * 1e3 / C_PF) * (-GL_NS * (v - EL) - ge * (v - EE) - gi * (v - EI) + current)
        held = ref > 0
        v = np.where(held, reset_n, v)
        ref[held] -= 1
        fired = (v >= VTH) & ~held
        v = np.where(fired, reset_n, v)
        ref[fired] = ref_steps
        ring[s % (d_x + 1)] = fired
        if fired.any() and times[s] >= WARM:
            tr, nn = np.nonzero(fired)
            rec_tr.append(tr); rec_n.append(nn); rec_t.append(np.full(len(tr), times[s] + DT, np.float32))
    tr = np.concatenate(rec_tr) if rec_tr else np.array([], int)
    nn = np.concatenate(rec_n) if rec_n else np.array([], int)
    tt = np.concatenate(rec_t) if rec_t else np.array([], np.float32)
    tt = tt - rng.uniform(0, DT, len(tt))          # sub-step timing within the integration step
    return record(design, p, net, n_tr, tr, nn, tt, rng)


def record(design, p, net, n_tr, tr, nn, tt, rng):
    """Recording layer and calibration counts."""
    unit = net['unit']
    counts = dict(base=np.zeros(len(unit)), stim=np.zeros(len(unit)))
    np.add.at(counts['base'], nn[tt < 0], 1)
    np.add.at(counts['stim'], nn[(tt >= 0) & (tt < .5)], 1)
    counts = {key: c / n_tr / (.25 if key == 'base' else .5) for key, c in counts.items()}
    n_units = len(design.area)
    keep = unit[nn] >= 0
    tr, uu, tt = tr[keep], unit[nn[keep]], tt[keep]
    if p.artifact_rate > 0:
        n_ev = rng.poisson(p.artifact_rate * (END - WARM), n_tr)
        ev_tr = np.repeat(np.arange(n_tr), n_ev)
        ev_t = rng.uniform(WARM, END, len(ev_tr))
        hit = rng.random((len(ev_tr), n_units)) < p.artifact_p
        e_i, e_u = np.nonzero(hit)
        tr = np.r_[tr, ev_tr[e_i]]; uu = np.r_[uu, e_u]
        tt = np.r_[tt, ev_t[e_i] + rng.normal(0, p.artifact_jitter, len(e_i))]
    order = np.lexsort((tt, uu, tr))
    tr, uu, tt = tr[order], uu[order], tt[order]
    spikes = [[np.array([], float) for _ in range(n_units)] for _ in range(n_tr)]
    if len(tr) == 0:
        return spikes, counts
    bounds = np.flatnonzero(np.r_[True, (tr[1:] != tr[:-1]) | (uu[1:] != uu[:-1]), True])
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        t = tt[lo:hi].astype(float)
        if p.lockout > 0 and len(t) > 1:
            kept = [t[0]]
            for x in t[1:]:
                if x - kept[-1] >= p.lockout:
                    kept.append(x)
            t = np.array(kept)
        t = t[(t >= WARM) & (t < END)]
        spikes[tr[lo]][uu[lo]] = t
    return spikes, counts
