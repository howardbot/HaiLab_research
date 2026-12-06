"""Add a time-bounded V3A excitatory current to the frozen recovery solver."""

import ast
from collections.abc import Mapping
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np

import mechanistic_recoverycomponents_model as recovery
from mechanistic_lif_crossarea import POOL_NAMES, POOL_SIZE


RECOVERY_SOURCE_SHA256 = 'a9cb07b0caacab6e96d2540f671cdb5951e9fdfc782ba5db554a798f386d5e89'
V3A = 1
PROJECTOR_POOL = POOL_NAMES.index('projection_v3a')
PULSE_FIELDS = {'onset_s', 'duration_s', 'amplitude_pa'}
INJECTION_ARGS = ('perturbation_start_step', 'perturbation_stop_step',
                  'perturbation_target_units', 'perturbation_amplitude_pa')


def target_units(network):
    """Return observed V3A E cells and E cells of its hidden projector pool."""
    nobs = network['n_observed']
    area = np.asarray(network['area'])
    inhibitory = np.asarray(network['inhibitory'])
    pools = np.asarray(network['hidden_pool_indices'])
    observed = np.asarray(network['observed_area'])
    if (not isinstance(nobs, (int, np.integer)) or not 0 < nobs < area.size
            or area.ndim != 1 or inhibitory.shape != area.shape or inhibitory.dtype != np.bool_
            or observed.shape != (nobs,) or not np.array_equal(observed, area[:nobs])):
        raise ValueError('Expected the archived observed network layout')
    if (pools.shape != (len(POOL_NAMES), POOL_SIZE) or not np.issubdtype(pools.dtype, np.integer)
            or not np.array_equal(np.unique(pools), np.arange(nobs, area.size))
            or np.any(area[pools[PROJECTOR_POOL]] != V3A)):
        raise ValueError('Expected a distinct hidden V3A projector pool')
    direct = np.flatnonzero((observed == V3A) & ~inhibitory[:nobs])
    projector = pools[PROJECTOR_POOL]
    projector = projector[~inhibitory[projector]]
    if not direct.size or not projector.size:
        raise ValueError('The target must contain observed and projector excitatory V3A cells')
    return np.sort(np.concatenate((direct, projector))).astype(np.intp, copy=False)


def pulse_steps(p, perturbation):
    if not isinstance(perturbation, Mapping) or set(perturbation) != PULSE_FIELDS:
        raise ValueError('Perturbation requires onset_s, duration_s and amplitude_pa')
    onset, duration, amplitude = (float(perturbation[key]) for key in ('onset_s', 'duration_s', 'amplitude_pa'))
    if not np.isfinite((onset, duration, amplitude)).all() or duration <= 0 or amplitude == 0:
        raise ValueError('Perturbation onset, positive duration and nonzero amplitude must be finite')
    times = np.array([onset, onset + duration])
    if not np.isfinite(times).all() or not p.start_s - 1e-12 <= onset < times[1] <= p.end_s + 1e-12:
        raise ValueError('The complete pulse must lie in the simulation interval')
    grid = np.rint((times - p.start_s) / p.dt_s)
    if (not np.allclose(p.start_s + grid * p.dt_s, times, atol=1e-12, rtol=0)
            or not 0 <= grid[0] < grid[1]):
        raise ValueError('Both pulse edges must align to distinct integration steps')
    return int(grid[0]), int(grid[1]), amplitude


@lru_cache(maxsize=1)
def recovery_source():
    filename = Path(recovery.__file__).resolve()
    source = filename.read_bytes()
    if hashlib.sha256(source).hexdigest() != RECOVERY_SOURCE_SHA256:
        raise ValueError('Frozen recovery solver fingerprint differs')
    return filename, source


@lru_cache(maxsize=1)
def perturbed_solver():
    """Compile the pinned solver with one insertion before membrane updates."""
    filename, source = recovery_source()
    tree = ast.parse(source, filename=str(filename))
    function, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'simulate')
    loop, = (node for node in function.body if isinstance(node, ast.For)
             and ast.dump(node.target) == ast.dump(ast.Name(id='k', ctx=ast.Store())))
    assignment = ast.parse("current = network['baseline_current_pa'] + visual + p.noise_sd_pa * noise - w").body[0]
    location, = (index for index, node in enumerate(loop.body) if ast.dump(node) == ast.dump(assignment))
    insertion = ast.parse(
        'if perturbation_start_step <= k < perturbation_stop_step:\n'
        '    current[:, perturbation_target_units] += perturbation_amplitude_pa\n'
    ).body[0]
    loop.body.insert(location + 1, ast.copy_location(insertion, loop.body[location]))
    function.args.kwonlyargs.extend(ast.arg(arg=name) for name in INJECTION_ARGS)
    function.args.kw_defaults.extend([None] * len(INJECTION_ARGS))
    patched = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = vars(recovery).copy()
    exec(compile(patched, str(filename), 'exec'), namespace)
    return namespace['simulate']


def simulate(network, p, pulses, *, perturbation=None, **controls):
    """Use the original solver, or add uniform current on a half-open pulse."""
    recovery_source()
    if perturbation is None:
        return recovery.simulate(network, p, pulses, **controls)
    recovery.lif.validate(p)
    start, stop, amplitude = pulse_steps(p, perturbation)
    units = target_units(network)
    injection = dict(zip(INJECTION_ARGS, (start, stop, units, amplitude), strict=True))
    result = perturbed_solver()(network, p, pulses, **controls, **injection)
    result.update({name: np.asarray(value) for name, value in injection.items()})
    return result
