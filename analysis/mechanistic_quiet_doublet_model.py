"""Allow early release after a quiet period in a fixed modeled E-cell subset."""

import ast
from functools import lru_cache

import numpy as np

import mechanistic_burst_control_model as burst
import mechanistic_refractoryphenotype_experiment as phenotype


QUIET_S = .015


class QuietRelease:
    def __init__(self, n_trials, clock, eligible_units, dt, relax):
        self.last = np.zeros((n_trials, len(eligible_units)), dtype=np.int32)
        self.relax = relax
        self.quiet = round(QUIET_S / dt)
        self.eligible_units = eligible_units
        self.clock = clock
        self.exempt = np.zeros_like(self.last, dtype=bool)

    def update(self, trial, unit, step, hold, clamp):
        eligible = self.eligible_units[unit] & (step - self.last[trial, unit] >= self.quiet)
        self.last[trial, unit] = step
        self.exempt.fill(False)
        self.exempt[trial[eligible], unit[eligible]] = self.relax
        reduction = np.where(eligible, hold - self.clock, 0)
        return hold - reduction, clamp - reduction


@lru_cache(maxsize=1)
def solver():
    filename, source = burst.recovery_source()
    tree = ast.parse(source, filename=str(filename))
    function, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'simulate')
    loop, = (node for node in function.body if isinstance(node, ast.For)
             and isinstance(node.target, ast.Name) and node.target.id == 'k')

    def position(body, line):
        match = ast.dump(ast.parse(line).body[0])
        index, = (index for index, statement in enumerate(body) if ast.dump(statement) == match)
        return index

    setup = ast.parse('adapt = PostSpikeConductance(recovery_g.shape, p.dt_s, jump_ns, "every_spike")').body
    at = function.body.index(loop)
    function.body[at:at] = setup
    at = position(loop.body, "current = network['baseline_current_pa'] + visual + p.noise_sd_pa * noise - w")
    new_noise = ast.parse('''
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
    loop.body[at:at + 1] = [*new_noise, loop.body[at], *add_fast]
    voltage_call, = (node for node in ast.walk(loop) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Name) and node.func.id == 'recovery_voltage_step')
    if ast.unparse(voltage_call.args[4]) != 'recovery_g':
        raise ValueError('Unexpected frozen voltage equation')
    voltage_call.args[4] = ast.parse('recovery_g + adapt.value', mode='eval').body
    emitted, = (statement for statement in loop.body if isinstance(statement, ast.If)
                and ast.unparse(statement.test) == 'fired.any()')
    at = position(emitted.body, 'spike_hold_steps.append(hold_steps.astype(np.int8))')
    emitted.body[at:at] = ast.parse('hold_steps, clamp_steps = quiet.update(tr, un, k + 1, hold_steps, clamp_steps)').body
    at = position(loop.body, 'feedback_spikes = fired[:, targets_with_feedback]')
    loop.body[at + 1:at + 1] = ast.parse('adapt.update(feedback_spikes & ~quiet.exempt[:, targets_with_feedback], k + 1)').body
    names = ('private_coefficient', 'regional_coefficient', 'global_coefficient', 'exchange', 'fast_current', 'jump_ns', 'quiet')
    function.args.kwonlyargs.extend(ast.arg(arg=name) for name in names)
    function.args.kw_defaults.extend([None] * len(names))
    program = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = dict(vars(burst.recovery), PostSpikeConductance=burst.PostSpikeConductance)
    exec(compile(program, str(filename), 'exec'), namespace)
    return namespace['simulate']


def simulate(network, controls, setup, background, jump_ns, dc_pa, release_s, relax):
    fast, scale, regional = background
    if release_s == 0.:
        return burst.simulate(network, controls, setup, *background, jump_ns=jump_ns,
                              trigger='every_spike', dc_pa=dc_pa)
    p, mechanism, pulses, rise = setup
    area, nobs = network['observed_area'], network['n_observed']
    standard = round(p.refractory_s / p.dt_s)
    short = round(release_s / p.dt_s)
    clamp = round(burst.recovery.RESET_CLAMP_S / p.dt_s)
    if standard != phenotype.STANDARD_STEPS or not np.isclose(short * p.dt_s, release_s) or not standard - clamp < short < standard:
        raise ValueError('Early release requires a positive, grid-aligned clamp and shorter absolute hold')
    changed = dict(network)
    current = network['baseline_current_pa'].copy()
    current[:nobs] += np.asarray(dc_pa)[area] * ~network['inhibitory'][:nobs]
    changed['baseline_current_pa'] = current
    transfer = burst.transfer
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
                    refractory_steps_by_unit=np.full(len(network['area']), standard, dtype=int))
    fast_current = transfer.phase.engine.BackgroundCurrent(p, pulses, network, settings, fast, True, scale, 0.) if fast else None
    eligible_units = phenotype.allocate(network)[phenotype.SPARSE] < standard
    quiet = QuietRelease(controls['n_trials'], short, eligible_units, p.dt_s, relax)
    return solver()(changed, p, pulses, **settings, private_coefficient=private,
                    regional_coefficient=shared, global_coefficient=global_weight, exchange=exchange,
                    fast_current=fast_current, jump_ns=jump_ns, quiet=quiet)
