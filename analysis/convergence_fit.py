"""Training-half design, rate calibration, kernel fit and held-out evaluation for the convergence loop."""
from dataclasses import replace
import numpy as np
from convergence_metrics import (STIM, T0, binned, condition_residual, errors, summary)
from dataclasses import replace
from convergence_model import (BASIS_CENTERS, C_PF, DT, EL, GL_NS, T_REF, UNTUNED, VRESET, VTH, Design,
                               basis, build, kernel, onset_step, simulate)

ONE_COND, ONE_BLOCK = np.tile(np.arange(96), 2), np.resize([1, 3, 5, 7], 192)

HIDDEN_TARGET = dict(e=(4., 6.), i=(10., 15.))   # Hz baseline / stimulus for unrecorded neurons
PASS_FACTOR = 2.


def make_design(train, max_k=6):
    """Per-unit targets, shrunk tuning, members per unit and slow session path, from the training half."""
    counts = binned(train)
    area, cond, block = train['area'], train['cond'], train['block']
    base = counts[:, :, :250].sum(2).mean(0) / .25
    stim_counts = counts[:, :, STIM[0]:STIM[1]].sum(2).astype(float)
    stim = stim_counts.mean(0) / .5
    n_cond = cond.max() + 1
    raw = np.array([stim_counts[cond == c].mean(0) for c in range(n_cond)]).T
    raw = raw / np.maximum(raw.mean(1, keepdims=True), 1e-9)
    # split-half reliability of condition means, per unit (first two vs last two repeats)
    rep = np.zeros(len(cond), int)
    for c in range(n_cond):
        rep[np.flatnonzero(cond == c)] = np.arange((cond == c).sum())
    halves = [np.array([stim_counts[(cond == c) & (rep % 2 == h)].mean(0) for c in range(n_cond)]).T for h in (0, 1)]
    rel = np.array([np.corrcoef(halves[0][j], halves[1][j])[0, 1] if halves[0][j].std() > 0 else 0. for j in range(len(area))])
    rel = np.clip(np.nan_to_num(2 * rel / (1 + rel)), 0, 1)       # Spearman-Brown for full data
    tuning = np.clip(1 + rel[:, None] * (raw - 1), 0, None)
    # members per unit from the 1-2 ms vs 2-4 ms ISI ratio before onset: R_k ~ (k - 1) / (2k)
    k = np.ones(len(area), int)
    for j in range(len(area)):
        isi = np.concatenate([np.diff(row[j][row[j] < 0]) for row in train['spikes'] if (row[j] < 0).sum() > 1] or [np.array([])])
        n12, n24 = np.sum((isi >= 1e-3) & (isi < 2e-3)), np.sum((isi >= 2e-3) & (isi < 4e-3))
        if n24 >= 20:
            r = min(n12 / n24, .49)
            k[j] = int(np.clip(np.rint(1 / (1 - 2 * r)), 1, max_k))
    # slow session path: area population rate deviation (-250..500 ms) per session; even sessions interpolated
    path = np.zeros((2, 9))
    for a in (0, 1):
        pop = counts[:, area == a, :750].sum(2).mean(1) / .75
        for b in np.unique(block):
            path[a, b] = pop[block == b].mean()
        odd = np.unique(block)
        full = np.interp(np.arange(1, 9), odd, path[a, odd])
        path[a, 1:] = full - full.mean()
    return Design(area=area, k=k, tuning=tuning, base_rate=base, stim_rate=stim, block_path=path,
                  extra=dict(reliability=rel))


def fi_table(sigma, tau=.005, reset=VRESET, currents=np.linspace(-600, 600, 121), reps=200, seed=0):
    """Rate of an uncoupled LIF neuron (same physics) versus mean current, with private OU noise.

    Negative (hyperpolarizing) currents are included: with large noise a neuron fires at zero
    mean input, and calibration must be able to push a low-rate unit below that.
    """
    rng = np.random.default_rng(seed)
    n = len(currents)
    v = np.full((reps, n), EL, np.float32)
    ref = np.zeros((reps, n), np.int32)
    x = rng.standard_normal((reps, n), np.float32)
    rho = np.exp(-DT / tau); inn = np.sqrt(1 - rho ** 2)
    spikes = np.zeros(n)
    steps = round(1. / DT)
    for s in range(steps):
        x = rho * x + inn * rng.standard_normal((reps, n), np.float32)
        v = v + np.float32(DT * 1e3 / C_PF) * (-GL_NS * (v - EL) + currents[None, :] + sigma * x)
        held = ref > 0
        v[held] = reset; ref[held] -= 1
        fired = (v >= VTH) & ~held
        v[fired] = reset; ref[fired] = round(T_REF / DT)
        if s * DT >= .2:
            spikes += fired.sum(0)
    return currents, spikes / reps / .8


def finv(rate, table):
    currents, rates = table
    rates = np.maximum.accumulate(rates + np.arange(len(rates)) * 1e-6)
    return np.interp(rate, rates, currents)


_TABLES = {}


def fi_tables(p):
    """One f-I table per area, at that area's private noise (cached)."""
    out = []
    for a in (0, 1):
        key = (round(float(p.sigma_private[a]), 3), round(float(p.tau_private), 5), round(float(p.v_reset[a]), 2))
        if key not in _TABLES:
            _TABLES[key] = fi_table(*key)
        out.append(_TABLES[key])
    return out


def as_tables(tables):
    """Accept either one (currents, rates) table or one table per area."""
    return [tables, tables] if np.ndim(tables[0]) == 1 else list(tables)


def finv_area(rate, tables, area):
    out = np.empty(len(area))
    for a in (0, 1):
        m = area == a
        out[m] = finv(np.asarray(rate)[m], tables[a])
    return out


def neuron_targets(design, p, net):
    """Per-neuron targets; a member's target is its unit's recorded rate split evenly over members."""
    unit, inh = net['unit'], net['inh']
    b = np.where(unit >= 0, np.maximum(design.base_rate[np.maximum(unit, 0)], .2) / net['k'][np.maximum(unit, 0)], 0.)
    s = np.where(unit >= 0, np.maximum(design.stim_rate[np.maximum(unit, 0)], .2) / net['k'][np.maximum(unit, 0)], 0.)
    b = np.where(unit < 0, np.where(inh, HIDDEN_TARGET['i'][0], HIDDEN_TARGET['e'][0]), b)
    s = np.where(unit < 0, np.where(inh, HIDDEN_TARGET['i'][1], HIDDEN_TARGET['e'][1]), s)
    return b, s


def kernel_mean(p):
    t = np.arange(0, .5, DT)
    if p.drive_mode == 'basis':
        return onset_step(p, t).mean(0)
    return kernel(p, t).mean(0)


def fit_drive_basis(design, p, net, currents, train, train_summary, ceiling, table, iters=8, damp=.7, seed=600):
    """Fit per-area basis weights to the training population PSTH by simulate-and-correct.

    The PSTH gap is mapped to current through the population f-I slope, then projected onto
    the bumps. Soft constraints keep the tuned drive at zero mean over 0..500 ms and the untuned
    drive at zero mean over -250..0 ms, so rate calibration keeps owning the mean levels.
    """
    nb = len(BASIS_CENTERS)
    if p.drive_mode != 'basis':
        p = replace(p, drive_mode='basis', basis_w=tuple(np.zeros(2 * nb)))
    currents = calibrate(design, p, net, ONE_COND, ONE_BLOCK, table, currents, iters=2, seed=seed)
    target = area_psth(train)
    centers = T0 + (np.arange(len(target[0])) + .5) * .01
    B = basis(centers)
    post, pre = (centers >= 0) & (centers < .5), centers < 0
    c_tuned = np.where(~UNTUNED, B[:, post].mean(1), 0.)
    c_untuned = np.where(UNTUNED, B[:, pre].mean(1), 0.)
    design_m = np.vstack([B.T, 10 * c_tuned, 10 * c_untuned, .05 * np.eye(nb)])
    tables = as_tables(table)
    member = net['unit'] >= 0
    w = np.asarray(p.basis_w, float).reshape(2, nb)
    cond, block = ONE_COND, ONE_BLOCK
    for it in range(iters):
        sp, _ = simulate(design, p, net, currents, cond, block, seed + 10 + it)
        model = area_psth(as_session(sp, design, cond, block))
        operating = currents['base'] + .5 * currents['visual']
        f_slope = np.empty(len(operating))
        for a in (0, 1):
            m = net['area'] == a
            f_slope[m] = np.interp(operating[m], tables[a][0], np.gradient(tables[a][1], tables[a][0]))
        for a in (0, 1):
            units = np.flatnonzero(design.area == a)
            gain = np.mean([f_slope[member & (net['unit'] == r)].sum() for r in units])
            d_current = (target[a] - model[a]) / max(gain, 1e-3)
            rhs = np.r_[d_current, 0., 0., np.zeros(nb)]
            w[a] += damp * np.linalg.lstsq(design_m, rhs, rcond=None)[0]
        p = replace(p, basis_w=tuple(w.ravel()))
        currents = calibrate(design, p, net, ONE_COND, ONE_BLOCK, table, currents, iters=1, seed=seed + 50 + it)
    return p, currents


def calibrate(design, p, net, cond, block, table, currents=None, iters=5, seed=100, damp=.8, tol=None):
    """Match each neuron's baseline and 0..500 ms rate to its target, in current space.

    With tol, stop once every recorded unit is within tol (relative, floor 0.5 Hz) of its targets.
    """
    tables = as_tables(table)
    area = net['area']
    b_t, s_t = neuron_targets(design, p, net)
    kbar = np.maximum(kernel_mean(p)[net['area']], .05)
    if currents is None:
        base = finv_area(b_t, tables, area)
        currents = dict(base=base.astype(np.float32),
                        visual=((finv_area(s_t, tables, area) - base) / kbar).astype(np.float32))
    unit, k = net['unit'], net['k']
    member = unit >= 0
    for it in range(iters):
        spikes, counts = simulate(design, p, net, currents, cond, block, seed + it)
        # Members are judged by their recorded unit after merging, lockout and shared events,
        # so the unit (not each neuron) reaches its target rate.
        n_tr = len(spikes)
        u_base = np.array([sum((row[j] < 0).sum() for row in spikes) for j in range(len(design.area))]) / n_tr / .25
        u_stim = np.array([sum(((row[j] >= 0) & (row[j] < .5)).sum() for row in spikes) for j in range(len(design.area))]) / n_tr / .5
        meas_b = np.where(member, u_base[np.maximum(unit, 0)] / k[np.maximum(unit, 0)], counts['base'])
        meas_s = np.where(member, u_stim[np.maximum(unit, 0)] / k[np.maximum(unit, 0)], counts['stim'])
        if tol is not None:
            err = np.r_[np.abs(u_base - design.base_rate) / np.maximum(design.base_rate, .5 / tol),
                        np.abs(u_stim - design.stim_rate) / np.maximum(design.stim_rate, .5 / tol)]
            if err.max() < tol:
                break
        db = finv_area(b_t, tables, area) - finv_area(meas_b, tables, area)
        ds = finv_area(s_t, tables, area) - finv_area(meas_s, tables, area)
        currents = dict(currents, base=(currents['base'] + damp * db).astype(np.float32),
                        visual=(currents['visual'] + damp * (ds - db) / kbar).astype(np.float32))
    return currents


def short_gap_share(session, lo=1e-3, hi=8e-3, top=32e-3):
    """Per unit: share of pre-onset gaps in [lo, hi) among gaps below top, and the gap count."""
    n_units = len(session['area'])
    num, den = np.zeros(n_units), np.zeros(n_units)
    for row in session['spikes']:
        for j in range(n_units):
            sp = row[j][row[j] < 0]
            if len(sp) > 1:
                d = np.diff(sp)
                num[j] += np.sum((d >= lo) & (d < hi))
                den[j] += np.sum(d < top)
    return num / np.maximum(den, 1), den


def unit_fano(summ, area):
    """Per recorded unit (global order): Fano factor and whether it is usable."""
    f, ok = np.full(len(area), np.nan), np.zeros(len(area), bool)
    for a in (0, 1):
        idx = np.flatnonzero(area == a)
        f[idx], ok[idx] = summ[a]['fano'], summ[a]['fano_ok']
    return f, ok


def calibrate_units(design, p, net, currents, train, train_summary, iters=6, seed=800, damp=.7):
    """Per-unit calibration on the training half (R8).

    Each recorded unit gets its own trial-gain sd (matching its Fano factor; excess Fano grows
    roughly as mean count x gain variance) and its own member synchrony (matching its share of
    1-8 ms gaps before onset, for units merged from two or more neurons). Hidden neurons keep
    the area values. Rates are re-calibrated after each step.
    """
    area, unit = net['area'], net['unit']
    member, idx = unit >= 0, np.maximum(unit, 0)
    gain = np.asarray(currents.get('gain_unit', np.array(p.trial_gain_unit)[area]), float).copy()
    sync = np.asarray(currents.get('sync', np.array(p.member_shared)[area]), float).copy()
    g_unit = np.array([gain[member & (unit == r)][0] for r in range(len(design.area))])
    s_unit = np.array([sync[member & (unit == r)][0] for r in range(len(design.area))])
    f_real, ok_real = unit_fano(train_summary, design.area)
    short_real, n_real = short_gap_share(train)
    mean_count = design.stim_rate * .5
    multi = design.k >= 2 if p.use_members else np.zeros(len(design.area), bool)
    if p.tau_unit > 0 and p.tau_unit != p.tau_private:
        multi = np.ones(len(design.area), bool)      # slow unit noise also shapes single-neuron units
    tables = fi_tables(p)
    for it in range(iters):
        cur = dict(currents, gain_unit=np.where(member, g_unit[idx], gain).astype(np.float32),
                   sync=np.where(member, s_unit[idx], sync).astype(np.float32))
        sp, _ = simulate(design, p, net, cur, train['cond'], train['block'], seed + it)
        model = as_session(sp, design, train['cond'], train['block'])
        f_model, ok_model = unit_fano(summary(model), design.area)
        short_model, n_model = short_gap_share(model)
        ok = ok_real & ok_model & np.isfinite(f_model)
        g2 = g_unit ** 2 + damp * np.where(ok, (f_real - f_model) / np.maximum(mean_count, 1.), 0.)
        g_unit = np.sqrt(np.clip(g2, 0., 1.))
        usable = multi & (n_real >= 30) & (n_model >= 30)
        s_unit = np.clip(s_unit + damp * 2 * np.where(usable, short_real - short_model, 0.), 0., .95)
        currents = calibrate(design, p, net, ONE_COND, ONE_BLOCK, tables, cur, iters=1, seed=seed + 50 + it)
    return dict(currents, gain_unit=np.where(member, g_unit[idx], gain).astype(np.float32),
                sync=np.where(member, s_unit[idx], sync).astype(np.float32))


def as_session(spikes, design, cond, block):
    return dict(spikes=spikes, area=design.area, cond=np.asarray(cond), block=np.asarray(block))


def area_psth(session):
    c = binned(session)
    out = []
    for a in (0, 1):
        x = c[:, session['area'] == a].astype(float)
        out.append(x.reshape(len(x), x.shape[1], -1, 10).sum(3).mean((0, 1)) / .01)
    return out


def fit_kernel(design, p, net, currents, train_psth, table, cond, block, seed=500):
    """Coordinate search of the per-area kernel against the training population PSTH."""
    grids = dict(latency=np.arange(.03, .081, .005), tau_rise=[.005, .01, .02],
                 tau_decay=[.02, .04, .06, .1, .2], sustained=[.2, .35, .5, .65, .8])

    def loss(q, cur):
        kq = np.maximum(kernel_mean(q), .05)
        k0 = np.maximum(kernel_mean(p), .05)
        scaled = dict(base=cur['base'], visual=(cur['visual'] * (k0 / kq)[net['area']]).astype(np.float32))
        sp, _ = simulate(design, q, net, scaled, cond, block, seed)
        ps = area_psth(as_session(sp, design, cond, block))
        return [float(np.sqrt(np.mean((ps[a] - train_psth[a]) ** 2))) for a in (0, 1)], scaled

    best, _ = loss(p, currents)
    for _ in range(2):
        for name, grid in grids.items():
            for a in (0, 1):
                for value in grid:
                    vals = list(getattr(p, name)); vals[a] = value
                    q = replace(p, **{name: tuple(vals)})
                    err, scaled = loss(q, currents)
                    if err[a] < best[a] - 1e-3:
                        best[a] = err[a]; p, currents = q, scaled
    return p, currents, best


def evaluate(design, p, net, currents, test, test_summary, ceiling, seeds=(11, 12, 13, 14, 15, 16, 17, 18)):
    """Held-out errors for each seed, normalized errors and pass flags against 2 x ceiling."""
    rows = []
    for sd in seeds:
        sp, _ = simulate(design, p, net, currents, test['cond'], test['block'], sd)
        e = errors(summary(as_session(sp, design, test['cond'], test['block'])), test_summary)
        rows.append(e)
    out = {}
    for key in rows[0]:
        vals = [r[key] for r in rows]
        c = ceiling[f'{key[0]}|{key[1]}']
        m = float(np.nanmean(vals))
        out[f'{key[0]}|{key[1]}'] = dict(error=m, seed_errors=vals, ceiling=c, ratio=m / c if c > 0 else np.inf,
                                         passed=bool(m <= PASS_FACTOR * c))
    return out
