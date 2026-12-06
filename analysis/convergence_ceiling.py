"""Real-data repeatability ceiling: median real-vs-real error over drift-balanced 4/4 session splits.

Each half takes two of sessions 1-4 and two of sessions 5-8 (18 distinct splits), so the
ceiling reflects sampling repeatability rather than early-versus-late drift.
Run: OPENBLAS_NUM_THREADS=1 python analysis/convergence_ceiling.py
"""
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from convergence_metrics import errors, real_session, subset, summary
from paired_area_followup import ROOT

OUT = ROOT / 'results' / 'convergence_loop'
SPLITS = [a + b for a in itertools.combinations(range(1, 5), 2) if 1 in a
          for b in itertools.combinations(range(5, 9), 2)]


def pair_ceiling(pair_index):
    s = real_session(pair_index)
    errs = []
    for c in SPLITS:
        m = np.isin(s['block'], c)
        errs.append(errors(summary(subset(s, m)), summary(subset(s, ~m))))
    return s['name'], {f'{k[0]}|{k[1]}': float(np.nanmedian([e[k] for e in errs])) for k in errs[0]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        ceiling = dict(ex.map(pair_ceiling, range(4)))
    (OUT / 'ceiling.json').write_text(json.dumps(ceiling, indent=1) + '\n')
    keys = list(next(iter(ceiling.values())))
    print(f"{'metric|area':18s} " + ' '.join(f'{n:>12s}' for n in ceiling))
    for k in keys:
        print(f'{k:18s} ' + ' '.join(f'{ceiling[n][k]:12.4f}' for n in ceiling))


if __name__ == '__main__':
    main()
