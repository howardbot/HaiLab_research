# Combined recruitment and spike-triggered adaptation: evidence and parameter scale

Primary-literature check, 2026-11-12. This is a new explanatory note only;
earlier protocols, sources, fit results, graphs and readouts are unchanged.
Existing context was read first in `mechanistic_adaptation_literature_zh.md`,
`model_literature_notes.md`, and the inhibitory-recruitment literature audit.
No new simulation, fitting, outcome selection, or parameter search was used.

## What the proposed extra state means

Keep the autonomous conductance LIF membrane equation and the declared
stimulus-driven E/I resource/recruitment states. Add a per-trial/per-cell
negative-feedback current generated only by that model cell's own spikes:

```
C*dV/dt = gL*(EL-V) + gE*(EE-V) + gI*(EI-V) + Ibase + Ivisual + Inoise - w
dw/dt = -w/tau_w               between simulated spikes
w <- w+b                      at each simulated end-step spike
```

Here b and w have units pA and tau_w has units seconds. Decay continues during
refractory intervals and stimulus gaps. w is never reset at visual onset,
offset, or a second pulse. This is an effective spike-triggered adaptation
current, not a measured potassium-channel density. It does not include the
exponential spike-initiation or voltage-dependent adaptation terms of full
AdEx. A specific SK, M, sodium-dependent K, or sodium-pump mechanism would
require additional states and experiments; output firing curves alone do not
identify that molecular mechanism.

## Primary evidence and its limits

**Brette & Gerstner (2005), computational original research.** Their effective
AdEx example uses b=80.5 pA and tau_w=144 ms, with additional subthreshold
adaptation a=4 nS. These were fitted to a detailed regular-spiking model with
an M current, not to recorded V3A/CIP cells. It supplies a precedent for the
equation and an order-of-magnitude reference, not a transferable parameter
estimate. [Primary paper PDF](https://cenl.ucsd.edu/CompNeuro/Readings/week13/Brette-Gerstner%2BAdaptive-exponential-integrate-fire-effective%2BJNP%2B2005.pdf),
DOI [10.1152/jn.00686.2005](https://doi.org/10.1152/jn.00686.2005).

**Zaitsev et al. (2012), monkey DLPFC L2/3 slices.** Whole-cell recordings of
77 pyramidal neurons revealed multiple firing classes. In regular-spiking
cells, adaptation developed over the first three to six spikes, approximately
100–200 ms after current onset. This supports subsecond intrinsic feedback in
primate pyramidal cells while leaving b and a single decay time unspecified.
DLPFC is neither CIP nor V3A.
[Primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC3404790/), DOI
[10.1152/jn.00859.2011](https://doi.org/10.1152/jn.00859.2011).

**González-Burgos et al. (2019), macaque PPC 7a/LIP L3 slices.** Of 52 sampled
parietal pyramidal cells, 49 were regular spiking and three bursting; the
regular-spiking class showed progressive, relatively weak adaptation.
Adaptation did not differ by area when the same firing subtype was compared
with DLPFC. This is a nearby parietal precedent, not a direct CIP measurement
or support for uniform strong adaptation.
[Primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6759021/), DOI
[10.1523/JNEUROSCI.1210-19.2019](https://doi.org/10.1523/JNEUROSCI.1210-19.2019).

**Zaitsev et al. (2009), monkey DLPFC L2/3 interneurons.** The study examined
194 reconstructed interneurons and distinguished nonadapting fast-spiking,
continuous-adapting, and initial-adapting physiological classes. A single
shared b/tau across all synthetic E and I cells therefore remains a deliberate
restriction, not a universal primate interneuron property.
[Primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC2693619/), DOI
[10.1093/cercor/bhn198](https://doi.org/10.1093/cercor/bhn198).

**Cui et al. (2022), rat temporal-association L5/hippocampal slices.** Closed-loop
hyperpolarizing transients of 50–150 pA changed persistent-firing dynamics;
500-ms and 200-ms decays produced different outcomes. Importantly, each AP
reset the injected current to the fixed maximum: it did **not** add another
amplitude. The feedback was delayed 2 ms and disabled during the driving step.
Thus this experimentally supports the functional scale of subsecond negative
feedback, not the proposed additive b, visual transient, or primate-area model.
[Primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9581562/), DOI
[10.1523/JNEUROSCI.0570-22.2022](https://doi.org/10.1523/JNEUROSCI.0570-22.2022).

**Sanchez-Vives, Nowak & McCormick (2000), ferret V1 slices.** Twenty-second
current discharges produced adaptation with 1–10-s time constants and
12–75-s afterhyperpolarizations. Ion substitutions supported potassium-current
involvement. This is strong evidence that intrinsic outward currents can
reduce visual-cortical excitability, but it concerns much longer drive and
recovery than the proposed 200/500-ms state.
[Primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6772630/), DOI
[10.1523/JNEUROSCI.20-11-04286.2000](https://doi.org/10.1523/JNEUROSCI.20-11-04286.2000).

**Priebe, Churchland & Lisberger (2002), macaque MT.** Their spatial-transfer
and trialwise spike analyses argued against a simple recorded-cell
spike-caused mechanism for that experiment's rapid transient-to-sustained
transition. This is an important competing result: adding intrinsic feedback
is a testable hypothesis, not the default explanation of visual adaptation.
[Primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC2581621/), DOI
[10.1152/jn.00852.2001](https://doi.org/10.1152/jn.00852.2001).

**Li & Glickfeld (2023), awake mouse V1 L2/3.** Targeted experiments implicated
input-specific L4-to-L2/3 depression in brief-stimulus adaptation; both
excitatory and inhibitory inputs declined. Persistent hyperpolarization did
not account for their result. This provides an alternative to intrinsic
adaptation, rather than evidence that it should always be added.
[Primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10592405/), DOI
[10.1016/j.neuron.2023.07.003](https://doi.org/10.1016/j.neuron.2023.07.003).

A targeted search did not identify direct V3A/CIP measurements establishing
these b/tau values or a particular adaptation channel. That is a search
limitation, not proof of absence. No preprint is needed to motivate the fixed
illustrative candidates.

## Physical scale of b=10/25/50 pA and tau=200/500 ms

For additive jumps and stationary rate r spikes/s, the state equation gives
the time-average relation

```
mean(w) = b * tau_w * r
```

This is a current-balance identity for the effective model, not a Poisson
assumption or a prediction that the rate stays fixed after adding feedback.
At a hypothetical fixed 20 Hz, the corresponding mean outward currents are:

| Decay | b=10 pA | b=25 pA | b=50 pA |
|---|---:|---:|---:|
| 200 ms | 40 pA | 100 pA | 200 pA |
| 500 ms | 100 pA | 250 pA | 500 pA |

The candidate jumps are below the 80.5-pA effective-model example, but the
integrated current per spike b*tau can exceed it. In particular, 50 pA with
500 ms has 25 pA*s of charge-equivalent area versus approximately 11.6 pA*s
for 80.5 pA with 144 ms. It is a strong memory condition, not necessarily a
small perturbation. At the project's 10-nS leak, 100 pA corresponds to a
10-mV steady voltage shift in an isolated passive membrane; recurrence,
conductance, resets, and feedback alter this simple scale substantially.

After the same isolated spike, 47.2% of its current remains after a 150-ms gap
for tau=200 ms, versus 74.1% for tau=500 ms. A slower state can therefore carry
burst-triggered suppression across the desired subsecond window. This is a
deduction from the declared ODE, not a literature-measured CIP recovery.

## What could create an undershoot without changing the readout

Depression of a positive external visual input alone generally returns that
input toward its baseline value. Intrinsic w can temporarily exceed its
pre-input level after a strong onset burst while visual drive has declined.
The net current can then fall below the pre-input operating point, allowing a
rate undershoot without excluding synthetic inhibitory cells from the
observation. The possibility follows from the equations; an undershoot is not
guaranteed in a recurrent network.

Adapting synthetic I cells can lower their directly observed late firing, but
also removes inhibition from E cells and can cause disinhibition. Adapting E
cells alone preserves the recruited inhibitory opponent, but may leave pooled
I firing masking the E undershoot. Neither option is established for this
recording. Keep the pooled readout unchanged. If E-only versus all-cell
adaptation is compared, declare it as a separate fixed hypothesis before
outcomes, with the same fitting and validation budget.

An exponential current is an effective representation of slow outward
feedback. It is not itself a potassium conductance with an explicit reversal
potential, so extremely negative voltage excursions would be a reason to
inspect the approximation. Genuine potassium conductance, enhanced synaptic
inhibition, withdrawal of ongoing excitation, and dynamic threshold changes
can produce related output effects. Matching a trough cannot distinguish
those mechanisms.

## Recommendation before observing the next outcome

Retain the no-w control and the declared depression/recruitment forms, then
use a small fixed adaptation sensitivity rather than learning an arbitrary
time kernel. A 200-ms decay with 10/25/50-pA jumps spans modest to substantial
feedback in the project's units; a 500-ms option should be labeled a stronger
memory sensitivity. These are analyst-chosen candidates. The literature
motivates the mechanism and scale, not an optimum grid point.

Calibrate the baseline separately for each fixed mechanism: w is already
active during spontaneous model spiking, so reusing a no-w baseline current
would confound a response trough with a changed operating point. Freeze those
currents before fitting visual amplitudes. Start the full trial sufficiently
early (for example, at least five maximum adaptation time constants before
the scored baseline) and retain w throughout burn-in and scored epochs. Five
time constants only controls the deterministic initial-state residue; it is
not a proof of full recurrent-network stationarity. Check baseline drift
under the same predetermined protocol and report failure without rescue.

Keep the .2-ms clock, end-step spike jumps affecting the next step, refractory
handling, noise/graphs, observation counts, and no-w exact equivalence fixed.
Do not fit w to actual spike prefixes or late trial outcomes. Save the
adaptation trace, E/I-resolved synthetic rates, physical currents and pooled
response so a successful trough has an inspectable mechanism. After fitting,
paired pulses with no state reset can test its distinct recovery prediction;
they remain unvalidated model counterfactuals until comparable recordings
exist.
