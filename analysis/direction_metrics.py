"""Direction-sensitive cross-area statistics (simulation_network/convergence_protocol_zh.md, section 7).

Positive values mean CIP leads V3A. Both statistics use pooled population counts per area in
1 ms bins with the condition mean removed, in two windows that skip the 0-200 ms onset
transient; lags never cross a window edge.
"""
import numpy as np
from convergence_metrics import MS, T0, binned, condition_residual

SEGMENTS = ((-.25, 0.), (.2, 1.))     # s from EID 118
CCG_LAGS = np.arange(-20, 21)         # ms
ASYM_LAGS = np.arange(2, 11)          # ms; |lag| <= 1 ms is dominated by shared electrical events
OWN_LAGS = np.arange(1, 11)           # ms, autoregressive terms
CROSS_LAGS = np.arange(2, 11)         # ms, cross terms


def population_residuals(session):
    counts = binned(session)
    return [condition_residual(counts[:, session['area'] == a].sum(1, dtype=np.int64).astype(float), session['cond'])[0]
            for a in (0, 1)]


def segments(x):
    return [x[:, round((a - T0) / MS):round((b - T0) / MS)] for a, b in SEGMENTS]


def lagged_ccg(x, y, lags=CCG_LAGS):
    """Correlation of x(t) with y(t + lag) pooled over trials and windows; lag > 0 means x leads."""
    xs, ys = segments(x), segments(y)
    vx = sum((s ** 2).sum() for s in xs) / sum(s.size for s in xs)
    vy = sum((s ** 2).sum() for s in ys) / sum(s.size for s in ys)
    out = []
    for lag in lags:
        num = n = 0.
        for sx, sy in zip(xs, ys):
            width = sx.shape[1]
            a, b = (sx[:, :width - lag], sy[:, lag:]) if lag >= 0 else (sx[:, -lag:], sy[:, :width + lag])
            num += (a * b).sum()
            n += a.size
        out.append(num / n / np.sqrt(vx * vy) if vx > 0 and vy > 0 else 0.)
    return np.array(out)


def asymmetry(ccg, lags=CCG_LAGS):
    return float(ccg[np.isin(lags, ASYM_LAGS)].mean() - ccg[np.isin(lags, -ASYM_LAGS)].mean())


def _lagged(seg, lags, start):
    return np.stack([seg[:, start - l:seg.shape[1] - l].ravel() for l in lags], 1)


def granger(x, y):
    """GC(x -> y) = ln(residual variance of y from its own past / adding x's past)."""
    start = max(OWN_LAGS.max(), CROSS_LAGS.max())
    target, own, cross = [], [], []
    for sx, sy in zip(segments(x), segments(y)):
        target.append(sy[:, start:].ravel())
        own.append(_lagged(sy, OWN_LAGS, start))
        cross.append(_lagged(sx, CROSS_LAGS, start))
    target, own, cross = np.concatenate(target), np.concatenate(own), np.concatenate(cross)

    def residual_var(design):
        design = np.column_stack([np.ones(len(target)), design])
        beta = np.linalg.solve(design.T @ design, design.T @ target)
        return float(np.mean((target - design @ beta) ** 2))

    restricted, full = residual_var(own), residual_var(np.column_stack([own, cross]))
    return float(np.log(restricted / full)) if full > 0 else 0.


def directional_stats(session):
    cip, v3a = population_residuals(session)
    ccg = lagged_ccg(cip, v3a)
    forward, backward = granger(cip, v3a), granger(v3a, cip)
    return dict(ccg=ccg.tolist(), asym=asymmetry(ccg), gc_forward=forward, gc_backward=backward,
                gc_diff=forward - backward)
