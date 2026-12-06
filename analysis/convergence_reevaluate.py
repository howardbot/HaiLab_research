"""Re-score saved rounds with the current metric set and ceiling (used after the ccg_peak amendment).

Run: OPENBLAS_NUM_THREADS=1 python analysis/convergence_reevaluate.py R0 R1 ...
The previous evaluation.json of each round is kept as evaluation_before_ccg_peak.json.
"""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from convergence_fit import evaluate
from convergence_metrics import real_session, subset, summary
from convergence_model import Params, build
from paired_area_followup import ROOT

OUT = ROOT / 'results' / 'convergence_loop'


def score(args):
    round_name, pi = args
    s = real_session(pi)
    test = subset(s, s['block'] % 2 == 0)
    st = pickle.loads((OUT / round_name / 'state.pkl').read_bytes())[s['name']]
    p, d = Params(**st['params']), st['design']
    ceiling = json.loads((OUT / 'ceiling.json').read_text())[s['name']]
    return s['name'], evaluate(d, p, build(d, p, st['net_seed']), st['currents'], test, summary(test), ceiling)


def main():
    for round_name in sys.argv[1:]:
        folder = OUT / round_name
        old = folder / 'evaluation.json'
        keep = folder / 'evaluation_before_ccg_peak.json'
        if old.exists() and not keep.exists():
            keep.write_text(old.read_text())
        with ProcessPoolExecutor(4) as ex:
            table = dict(ex.map(score, [(round_name, pi) for pi in range(4)]))
        old.write_text(json.dumps(table, indent=1) + '\n')
        passed = sum(r['passed'] for v in table.values() for r in v.values())
        total = sum(len(v) for v in table.values())
        peak = ' '.join(f"{n}:{v['ccg_peak|both']['ratio']:.2f}{'ok' if v['ccg_peak|both']['passed'] else ''}" for n, v in table.items())
        print(f'{round_name}: passed {passed}/{total}; ccg_peak ratios {peak}')


if __name__ == '__main__':
    main()
