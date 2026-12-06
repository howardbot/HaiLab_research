"""Apply the adoption rule: candidate round versus its parent (simulation_network/convergence_protocol_zh.md).

Adopt when (more checks pass, or the summed error/ceiling falls by more than the larger
seed range of the two rounds) and no check regresses. A regression is a check that passed in
the parent, fails in the candidate, and whose error rose by more than that check's own
range across seeds in either round (four evaluation seeds).
Run: python analysis/convergence_decide.py PARENT CANDIDATE
"""
import json
import sys
import numpy as np
from paired_area_followup import ROOT

OUT = ROOT / 'results' / 'convergence_loop'
CAP = 50.


def load(name):
    return json.loads((OUT / name / 'evaluation.json').read_text())


def totals(ev):
    seeds = 0.
    for pair in ev.values():
        for r in pair.values():
            seeds = seeds + np.array([min(e / r['ceiling'], CAP) if np.isfinite(e) else CAP for e in r['seed_errors']])
    return seeds


def decide(parent, candidate):
    a, b = load(parent), load(candidate)
    pa = sum(r['passed'] for v in a.values() for r in v.values())
    pb = sum(r['passed'] for v in b.values() for r in v.values())
    ta, tb = totals(a), totals(b)
    gap = max(np.ptp(ta), np.ptp(tb))
    regress, noisy, gained = [], [], []
    for pair in a:
        for k in a[pair]:
            ra, rb = a[pair][k], b[pair][k]
            spread = max(np.ptp(ra['seed_errors']), np.ptp(rb['seed_errors']))
            if ra['passed'] and not rb['passed']:
                (regress if rb['error'] - ra['error'] > spread else noisy).append(f"{pair} {k} {ra['ratio']:.2f}->{rb['ratio']:.2f}")
            if rb['passed'] and not ra['passed']:
                gained.append(f"{pair} {k} {ra['ratio']:.2f}->{rb['ratio']:.2f}")
    better = bool(pb > pa or (ta.mean() - tb.mean()) > gap)
    adopt = better and not regress
    return dict(parent=parent, candidate=candidate, passed=(pa, pb), total=(round(ta.mean(), 1), round(tb.mean(), 1)),
                seed_gap=round(gap, 1), improved=better, regressions=regress, noise_flips=noisy, gained=gained, adopt=adopt)


if __name__ == '__main__':
    print(json.dumps(decide(sys.argv[1], sys.argv[2]), indent=1))
