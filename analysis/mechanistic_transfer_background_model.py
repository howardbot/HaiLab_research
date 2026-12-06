"""Redistribute slow background variance between private and within-area input."""

import ast
from functools import lru_cache

import numpy as np

import mechanistic_phase_background_experiment as phase
from mechanistic_v3a_perturbation_model import recovery, recovery_source


EXCHANGE_SEED_OFFSET = 155000003


def inherited(controls):
    global_fraction = controls['state_fraction'] * controls['state_cross_fraction']
    regional_fraction = controls['state_fraction'] * (1. - controls['state_cross_fraction'])
    return regional_fraction, global_fraction


def coefficients(regional, global_fraction):
    regional = np.asarray(regional, dtype=float)
    private = 1. - global_fraction - regional
    if (regional.shape != (2,) or not np.isfinite(regional).all()
            or not 0 <= global_fraction <= 1 or np.any(regional < 0.) or np.any(private < 0.)):
        raise ValueError('Slow variance fractions must be finite, nonnegative and sum to one')
    return np.sqrt(private), np.sqrt(regional), np.sqrt(global_fraction)


class SpectralExchange:
    """Give redistributed variance the time constant it had before the exchange."""

    def __init__(self, p, controls, area, regional, base):
        _, cross = inherited(controls)
        allocation = np.asarray(regional)
        delta = allocation - base
        increase = np.maximum(delta, 0.)
        decrease = np.maximum(-delta, 0.)
        self.private = np.sqrt(1. - cross - np.maximum(allocation, base))[area]
        self.regional = np.sqrt(np.minimum(allocation, base))[area]
        self.area = area
        # New within-area input replaces private input at its original clock.
        # New private input replaces regional input at the regional clock.
        tau = np.r_[np.full(2, p.noise_tau_s), np.full(len(area), controls['state_tau_s'])]
        self.decay = np.exp(-p.dt_s / tau)
        self.rms = np.sqrt(np.r_[increase, decrease[area]])
        self.innovation = self.rms * np.sqrt(1. - self.decay ** 2)
        self.rng = np.random.default_rng(controls['seed'] + EXCHANGE_SEED_OFFSET)
        self.state = self.rms * self.rng.standard_normal((controls['n_trials'], len(tau)))

    def next(self):
        self.state *= self.decay
        self.state += self.innovation * self.rng.standard_normal(self.state.shape)
        return self.state[:, self.area] + self.state[:, 2:]


@lru_cache(maxsize=1)
def repartitioned_solver():
    filename, source = recovery_source()
    tree = ast.parse(source, filename=str(filename))
    function, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'simulate')
    loop, = (node for node in function.body if isinstance(node, ast.For)
             and isinstance(node.target, ast.Name) and node.target.id == 'k')
    assignment = ast.parse("current = network['baseline_current_pa'] + visual + p.noise_sd_pa * noise - w").body[0]
    index, = (i for i, node in enumerate(loop.body) if ast.dump(node) == ast.dump(assignment))
    replacement = ast.parse('''
if state_fraction == 0.:
    noise = raw_private_noise.copy()
noise[:, :nobs] = (private_coefficient * private
                   + regional_coefficient * state_regional[:, network['observed_area']]
                   + global_coefficient * state_global)
if exchange is not None:
    noise[:, :nobs] += exchange.next()
''').body
    fast = ast.parse('''
if fast_current is not None:
    current[:, :nobs] += fast_current.next()
''').body
    loop.body[index:index + 1] = [*replacement, loop.body[index], *fast]
    names = ('private_coefficient', 'regional_coefficient', 'global_coefficient', 'fast_current', 'exchange')
    function.args.kwonlyargs.extend(ast.arg(arg=name) for name in names)
    function.args.kw_defaults.extend([None] * len(names))
    program = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = vars(recovery).copy()
    exec(compile(program, str(filename), 'exec'), namespace)
    return namespace['simulate']


def simulate(network, controls, setup, fast, scale, regional):
    base, global_fraction = inherited(controls)
    if tuple(regional) == (base, base):
        return phase.run(network, controls, setup, fast, True, post_scale=scale)
    p, mechanism, pulses, rise = setup
    private, shared, global_weight = coefficients(regional, global_fraction)
    area = network['observed_area']
    exchange = None
    private, shared = private[area], shared[area]
    if not np.isclose(p.noise_tau_s, controls['state_tau_s']):
        exchange = SpectralExchange(p, controls, area, regional, base)
        private, shared = exchange.private, exchange.regional
    visual = phase.prior.parent.VISUAL
    waveform = visual.waveform.match(p.dt_s, p.refractory_s, controls['aftercurrent_peak_pa'], visual.SPEED)
    settings = dict(**controls, mechanism=mechanism, tau_by_area=rise, **visual.MODEL,
                    earlier_waveform=waveform, state_threshold=visual.state.THRESHOLD,
                    refractory_steps_by_unit=np.full(len(network['area']), round(p.refractory_s / p.dt_s), dtype=int))
    current = phase.engine.BackgroundCurrent(p, pulses, network, settings, fast, True, scale, 0.) if fast else None
    return repartitioned_solver()(network, p, pulses, **settings, private_coefficient=private,
                                  regional_coefficient=shared, global_coefficient=global_weight,
                                  fast_current=current, exchange=exchange)
