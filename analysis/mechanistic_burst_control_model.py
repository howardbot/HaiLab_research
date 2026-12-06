"""Add a fast spike-triggered outward conductance to modeled excitatory readouts."""

import ast
from functools import lru_cache

import numpy as np

import mechanistic_transfer_background_model as transfer
from mechanistic_v3a_perturbation_model import recovery, recovery_source


TAU_S = .004
BURST_WINDOW_S = .008
TRIGGERS = ('every_spike', 'recent_pair')


class PostSpikeConductance:
    def __init__(self, shape, dt, jump_ns, trigger):
        self.value = np.zeros(shape)
        self.decay = np.exp(-dt / TAU_S)
        self.jump_ns = jump_ns
        self.recent_pair = trigger == 'recent_pair'
        self.window = round(BURST_WINDOW_S / dt)
        self.last = np.full(shape, -self.window - 1, dtype=np.int32) if self.recent_pair else None

    def update(self, fired, step):
        self.value *= self.decay
        if self.recent_pair:
            fresh = fired & (step - self.last < self.window)
            self.last[fired] = step
        else:
            fresh = fired
        self.value[fresh] += self.jump_ns


@lru_cache(maxsize=1)
def solver():
    filename, source = recovery_source()
    tree = ast.parse(source, filename=str(filename))
    function, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'simulate')
    loop, = (node for node in function.body if isinstance(node, ast.For)
             and isinstance(node.target, ast.Name) and node.target.id == 'k')
    setup = ast.parse('adapt = PostSpikeConductance(recovery_g.shape, p.dt_s, jump_ns, trigger)').body
    function.body[function.body.index(loop):function.body.index(loop)] = setup
    current = ast.parse("current = network['baseline_current_pa'] + visual + p.noise_sd_pa * noise - w").body[0]
    at, = (i for i, node in enumerate(loop.body) if ast.dump(node) == ast.dump(current))
    modify_noise = ast.parse('''
if private_coefficient is not None:
    if state_fraction == 0.:
        noise = raw_private_noise.copy()
    noise[:, :nobs] = (private_coefficient * private
                       + regional_coefficient * state_regional[:, network['observed_area']]
                       + global_coefficient * state_global)
    if exchange is not None:
        noise[:, :nobs] += exchange.next()
''').body
    add_fast = ast.parse('''
if fast_current is not None:
    current[:, :nobs] += fast_current.next()
''').body
    loop.body[at:at + 1] = [*modify_noise, loop.body[at], *add_fast]
    calls = [node for node in ast.walk(loop) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == 'recovery_voltage_step']
    call, = calls
    if ast.unparse(call.args[4]) != 'recovery_g':
        raise ValueError('Unexpected recovery voltage equation')
    call.args[4] = ast.parse('recovery_g + adapt.value', mode='eval').body
    launch = ast.parse('feedback_spikes = fired[:, targets_with_feedback]').body[0]
    at, = (i for i, node in enumerate(loop.body) if ast.dump(node) == ast.dump(launch))
    loop.body[at + 1:at + 1] = ast.parse('adapt.update(feedback_spikes, k + 1)').body
    arguments = ('private_coefficient', 'regional_coefficient', 'global_coefficient', 'exchange',
                 'fast_current', 'jump_ns', 'trigger')
    function.args.kwonlyargs.extend(ast.arg(arg=name) for name in arguments)
    function.args.kw_defaults.extend([None] * len(arguments))
    program = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = dict(vars(recovery), PostSpikeConductance=PostSpikeConductance)
    exec(compile(program, str(filename), 'exec'), namespace)
    return namespace['simulate']


def simulate(network, controls, setup, fast, scale, regional, *, jump_ns, trigger, dc_pa=(0., 0.), force=False):
    if trigger not in TRIGGERS or not np.isfinite(jump_ns) or jump_ns < 0.:
        raise ValueError('Invalid outward conductance')
    offsets = np.asarray(dc_pa)
    if offsets.shape != (2,) or not np.isfinite(offsets).all():
        raise ValueError('Expected a current offset for each area')
    if jump_ns == 0. and not force and not np.any(offsets):
        return transfer.simulate(network, controls, setup, fast, scale, regional)
    p, mechanism, pulses, rise = setup
    area, nobs = network['observed_area'], network['n_observed']
    changed = dict(network)
    current = network['baseline_current_pa'].copy()
    excitatory = ~network['inhibitory'][:nobs]
    current[:nobs] += offsets[area] * excitatory
    changed['baseline_current_pa'] = current
    base, global_fraction = transfer.inherited(controls)
    private = shared = global_weight = exchange = None
    if tuple(regional) != (base, base):
        private, shared, global_weight = transfer.coefficients(regional, global_fraction)
        private, shared = private[area], shared[area]
        if not np.isclose(p.noise_tau_s, controls['state_tau_s']):
            exchange = transfer.SpectralExchange(p, controls, area, regional, base)
            private, shared = exchange.private, exchange.regional
    visual = transfer.phase.prior.parent.VISUAL
    waveform = visual.waveform.match(p.dt_s, p.refractory_s, controls['aftercurrent_peak_pa'], visual.SPEED)
    settings = dict(**controls, mechanism=mechanism, tau_by_area=rise, **visual.MODEL,
                    earlier_waveform=waveform, state_threshold=visual.state.THRESHOLD,
                    refractory_steps_by_unit=np.full(len(network['area']), round(p.refractory_s / p.dt_s), dtype=int))
    fast_current = transfer.phase.engine.BackgroundCurrent(p, pulses, network, settings, fast, True, scale, 0.) if fast else None
    return solver()(changed, p, pulses, **settings, private_coefficient=private,
                    regional_coefficient=shared, global_coefficient=global_weight, exchange=exchange,
                    fast_current=fast_current, jump_ns=jump_ns, trigger=trigger)
