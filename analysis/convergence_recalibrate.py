"""Re-calibrate saved rounds with the current calibrator, then re-score (parameters unchanged).

Run: OPENBLAS_NUM_THREADS=1 python analysis/convergence_recalibrate.py R1 R3
Previous state.pkl / evaluation.json are kept with a _before_recalibration suffix.
"""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from convergence_fit import calibrate, evaluate, fi_tables
from convergence_loop import CAL_BLOCK, ONE, finalize
from convergence_metrics import real_session, subset, summary
from convergence_model import Params, build
from paired_area_followup import ROOT

OUT = ROOT / 'results' / 'convergence_loop'


def work(args):
    round_name, pi = args
    s = real_session(pi)
    test = subset(s, s['block'] % 2 == 0)
    st = pickle.loads((OUT / round_name / 'state.pkl').read_bytes())[s['name']]
    p, d = Params(**st['params']), st['design']
    net = build(d, p, st['net_seed'])
    currents = calibrate(d, p, net, ONE, CAL_BLOCK, fi_tables(p), st['currents'], iters=8, seed=300, tol=.03)
    train = subset(s, s['block'] % 2 == 1)
    p, currents = finalize(d, p, net, currents, train, summary(train))
    st = dict(st, params=__import__('dataclasses').asdict(p))
    ceiling = json.loads((OUT / 'ceiling.json').read_text())[s['name']]
    return s['name'], dict(st, currents=currents), evaluate(d, p, net, currents, test, summary(test), ceiling)


def main():
    for round_name in sys.argv[1:]:
        folder = OUT / round_name
        for name in ('state.pkl', 'evaluation.json'):
            backup = folder / name.replace('.', '_before_recalibration.')
            if not backup.exists():
                backup.write_bytes((folder / name).read_bytes())
        with ProcessPoolExecutor(4) as ex:
            rows = list(ex.map(work, [(round_name, pi) for pi in range(4)]))
        (folder / 'state.pkl').write_bytes(pickle.dumps({n: st for n, st, _ in rows}))
        table = {n: ev for n, _, ev in rows}
        (folder / 'evaluation.json').write_text(json.dumps(table, indent=1) + '\n')
        passed = sum(r['passed'] for v in table.values() for r in v.values())
        print(f'{round_name}: passed {passed}/64 after re-calibration')


if __name__ == '__main__':
    main()
