"""Summary statistics for the convergence loop (simulation_network/convergence_protocol_zh.md).

A session is a dict with spikes[trial][unit] (seconds relative to EID 118), area[unit]
(0 = CIP, 1 = V3A), cond[trial] (0..95) and block[trial] (1..8). Real and simulated
sessions go through the same functions; errors compare two sessions of equal design.
"""
import numpy as np
from paired_area_followup import PAIRS, load
from slow_component_diagnostics import raw_groups

T0, T1, MS = -.25, 1., 1e-3
NBIN = round((T1 - T0) / MS)
STIM = (250, 750)                     # 0..500 ms in 1 ms bins from T0
ISI_EDGES = np.array([0, 1, 2, 4, 8, 16, 32]) * MS
SHARP = .15 * MS
LAGS = np.arange(-10, 11)             # 5 ms bins
AREA_METRICS = ('psth', 'unit_rate', 'fano', 'pop_fano', 'within_corr', 'isi')
PAIR_METRICS = ('cross_corr', 'ccg', 'ccg_peak', 'sharp_peak')


def real_session(pair_index):
    """Complete export sessions (2201-2208) of one simultaneous pair."""
    a, b = (load(n) for n in PAIRS[pair_index])
    g = raw_groups(a)
    _, cidx = np.unique(a['cond'], axis=0, return_inverse=True)
    cidx = cidx.ravel()
    complete = [c for c in np.unique(g) if len(np.unique(cidx[g == c])) == cidx.max() + 1]
    keep = np.flatnonzero(np.isin(g, complete))
    spikes = []
    for i in keep:
        row = []
        for s in (a, b):
            t0 = s['ev'][118][i]
            row += [np.sort(np.asarray(u, float)) - t0 for u in s['spikes'][i]]
        spikes.append([u[(u >= T0) & (u < T1)] for u in row])
    area = np.r_[np.zeros(len(a['labels']), int), np.ones(len(b['labels']), int)]
    return dict(name='/'.join(PAIRS[pair_index]), spikes=spikes, area=area, cond=cidx[keep],
                block=np.searchsorted(complete, g[keep]) + 1, labels=list(a['labels']) + list(b['labels']))


def subset(session, mask):
    idx = np.flatnonzero(mask)
    return dict(session, spikes=[session['spikes'][i] for i in idx], cond=session['cond'][idx],
                block=session['block'][idx])


def binned(session):
    """trials x units x 1 ms bins over [T0, T1)."""
    out = np.zeros((len(session['spikes']), len(session['area']), NBIN), np.uint8)
    for i, row in enumerate(session['spikes']):
        for j, sp in enumerate(row):
            k = np.floor((sp - T0) / MS).astype(int)
            np.add.at(out[i, j], k[(k >= 0) & (k < NBIN)], 1)
    return out


def condition_residual(x, cond):
    """Remove condition means; also return residual degrees of freedom."""
    out = np.array(x, float)
    for c in np.unique(cond):
        m = cond == c
        out[m] -= out[m].mean(0)
    return out, len(cond) - len(np.unique(cond))


def corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else 0.


def isi_density(session, units):
    counts = np.zeros(len(ISI_EDGES) - 1)
    for row in session['spikes']:
        for j in units:
            sp = row[j][row[j] < 0]
            if len(sp) > 1:
                counts += np.histogram(np.diff(sp), ISI_EDGES)[0]
    return counts / (len(units) * len(session['spikes']) * abs(T0))


def sharp_peak(session):
    """Cross-area spike pairs within +-0.15 ms in 0..500 ms, minus next-trial shift, per 1000 CIP spikes."""
    def pooled(row, a):
        sp = np.concatenate([row[j] for j in np.flatnonzero(session['area'] == a)] or [np.array([])])
        return np.sort(sp[(sp >= 0) & (sp < .5)])
    cip = [pooled(r, 0) for r in session['spikes']]
    v3a = [pooled(r, 1) for r in session['spikes']]
    def pairs(a, b):
        lo, hi = np.searchsorted(b, a - SHARP, 'left'), np.searchsorted(b, a + SHARP, 'right')
        return int((hi - lo).sum())
    n = len(cip)
    raw = sum(pairs(cip[i], v3a[i]) for i in range(n))
    shift = sum(pairs(cip[i], v3a[(i + 1) % n]) for i in range(n))
    return 1000 * (raw - shift) / max(sum(len(c) for c in cip), 1)


def summary(session):
    counts = binned(session)
    cond, area = session['cond'], session['area']
    out = {}
    for a in (0, 1):
        units = np.flatnonzero(area == a)
        c = counts[:, units].astype(float)
        psth = c.reshape(len(c), len(units), -1, 10).sum(3).mean((0, 1)) / .01
        stim = c[:, :, STIM[0]:STIM[1]].sum(2)
        res, dof = condition_residual(stim, cond)
        var = (res ** 2).sum(0) / dof
        mean = stim.mean(0)
        pop_res, _ = condition_residual(stim.sum(1), cond)
        corrs = np.corrcoef(res.T) if len(units) > 1 else np.ones((1, 1))
        off = ~np.eye(len(units), dtype=bool)
        out[a] = dict(psth=psth, unit_rate=mean / .5, fano=np.where(mean > 0, var / np.maximum(mean, 1e-12), np.nan),
                      fano_ok=mean >= 2, pop_fano=float((pop_res ** 2).sum() / dof / max(stim.sum(1).mean(), 1e-12)),
                      within_corr=float(np.nanmean(corrs[off])) if len(units) > 1 else 0.,
                      isi=isi_density(session, units))
    pops = [counts[:, area == a, STIM[0]:STIM[1]].sum(1).astype(float) for a in (0, 1)]
    totals = [condition_residual(p.sum(1), cond)[0] for p in pops]
    fine = [condition_residual(p.reshape(len(p), -1, 5).sum(2), cond)[0] for p in pops]
    ccg = []
    for lag in LAGS:
        x, y = (fine[0][:, max(0, -lag):fine[0].shape[1] - max(0, lag)],
                fine[1][:, max(0, lag):fine[1].shape[1] - max(0, -lag)])
        ccg.append(corr(x.ravel(), y.ravel()))
    ccg = np.array(ccg)
    near, flank = np.abs(LAGS * 5) <= 5, (np.abs(LAGS * 5) >= 20) & (np.abs(LAGS * 5) <= 50)
    out['pair'] = dict(cross_corr=corr(*totals), ccg=ccg, ccg_peak=float(ccg[near].mean() - ccg[flank].mean()),
                       sharp_peak=sharp_peak(session))
    return out


def errors(model, real):
    """Per-metric discrepancy between two summaries; keys (metric, area) with area 'both' for pair metrics."""
    e = {}
    for a in (0, 1):
        m, r = model[a], real[a]
        ok = m['fano_ok'] & r['fano_ok']
        e[('psth', a)] = float(np.sqrt(np.mean((m['psth'] - r['psth']) ** 2)))
        e[('unit_rate', a)] = float(np.mean(np.abs(m['unit_rate'] - r['unit_rate'])))
        e[('fano', a)] = float(np.mean(np.abs(np.log(m['fano'][ok] / r['fano'][ok])))) if ok.any() else np.nan
        e[('pop_fano', a)] = float(abs(np.log(m['pop_fano'] / r['pop_fano'])))
        e[('within_corr', a)] = abs(m['within_corr'] - r['within_corr'])
        e[('isi', a)] = float(np.abs(m['isi'] - r['isi']).sum() / r['isi'].sum())
    m, r = model['pair'], real['pair']
    e[('cross_corr', 'both')] = abs(m['cross_corr'] - r['cross_corr'])
    e[('ccg', 'both')] = float(np.sqrt(np.mean((m['ccg'] - r['ccg']) ** 2)))
    e[('ccg_peak', 'both')] = abs(m['ccg_peak'] - r['ccg_peak'])
    e[('sharp_peak', 'both')] = abs(m['sharp_peak'] - r['sharp_peak'])
    return e
