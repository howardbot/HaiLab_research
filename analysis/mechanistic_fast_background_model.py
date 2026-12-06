"""Drive the frozen recovery solver with an autonomous fast background current."""

import ast
from functools import lru_cache

import numpy as np

from mechanistic_v3a_perturbation_model import recovery, recovery_source


FAST_TAU_S = .003
FAST_SEED_OFFSET = 93000001


class FastCurrent:
    """Two stationary OU inputs, with a shared or area-independent assignment."""

    def __init__(self, dt, n_trials, seed, observed_area, rms_pa, shared):
        if not np.isfinite(rms_pa) or rms_pa < 0:
            raise ValueError('The fast-current RMS must be finite and nonnegative')
        self.decay = np.exp(-dt / FAST_TAU_S)
        self.innovation = rms_pa * np.sqrt(1 - self.decay ** 2)
        self.rng = np.random.default_rng(int(seed) + FAST_SEED_OFFSET)
        self.state = rms_pa * self.rng.standard_normal((n_trials, 2))
        self.columns = np.zeros_like(observed_area) if shared else observed_area

    def next(self):
        self.state *= self.decay
        self.state += self.innovation * self.rng.standard_normal(self.state.shape)
        return self.state[:, self.columns]


@lru_cache(maxsize=1)
def driven_solver():
    """Add one current term to the pinned solver, before membrane integration."""
    filename, source = recovery_source()
    tree = ast.parse(source, filename=str(filename))
    function, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'simulate')
    loop, = (node for node in function.body if isinstance(node, ast.For)
             and isinstance(node.target, ast.Name) and node.target.id == 'k')
    assignment = ast.parse("current = network['baseline_current_pa'] + visual + p.noise_sd_pa * noise - w").body[0]
    index, = (i for i, node in enumerate(loop.body) if ast.dump(node) == ast.dump(assignment))
    insertion = ast.parse('current[:, :nobs] += fast_current.next()').body[0]
    loop.body.insert(index + 1, ast.copy_location(insertion, loop.body[index]))
    function.args.kwonlyargs.append(ast.arg(arg='fast_current'))
    function.args.kw_defaults.append(None)
    program = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = vars(recovery).copy()
    exec(compile(program, str(filename), 'exec'), namespace)
    return namespace['simulate']


def simulate(network, parameters, pulses, *, rms_pa, shared, **controls):
    if rms_pa == 0:
        recovery_source()
        return recovery.simulate(network, parameters, pulses, **controls)
    current = FastCurrent(parameters.dt_s, controls['n_trials'], controls['seed'],
                          network['observed_area'], rms_pa, shared)
    return driven_solver()(network, parameters, pulses, fast_current=current, **controls)
