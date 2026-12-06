# Literature-grounded two-area stochastic spiking prototype

Research notes for the HaiLab CIP/V3A project, 2026-11-09. Primary research sources only. No new empirical analysis was run. Recommendations below are modeling judgments, distinguished from published findings.

## Recommended first model

Use a **delayed stochastic point-process E/I network** for the first runnable prototype, with LIF/AdEx as an optional later mechanism sensitivity. The immediate target should be conditional firing intensity/probability, simulated spike rasters, and summary statistics under controlled stimulus timing, not exact deterministic prediction of the recorded spike times.

A suitable explicit form is

`lambda_i,r(t) = refractory_i(t) * f[ b_i + stimulus_i(condition_r,t-onset_r) + a_i*z_block(r) + c_i*u_r(t) + self_history_i(t) + sum_j J_ij * filtered_spikes_j(t-delay_ij) ]`.

Here `z_block` is a slow trial/block offset, `u_r(t)` a fast common input, and the last term is directed delayed coupling. Use a positive link `f`; the classical cited GLM uses an exponential link. A softplus link is a practical stability choice, not a detail established by the cited CIP studies. Use a hard absolute refractory mask or a negative short-history kernel. For discrete simulation, convert intensity in Hz to an event probability with `p=1-exp(-lambda*dt_seconds)`; use prior spikes only and state explicitly what at-most-one-spike-per-bin discretization approximates. Compare a smaller dt as a numerical sensitivity. If a refractory interval is used, cap/verify rates and monitor saturation rather than silently relying on clipping.

Match observed population sizes per recording (CIP 7–10, V3A 6–13) for observation-level comparisons, but **do not equate those small samples to the entire local cortical circuit**. Background/latent drive represents unobserved circuitry. An inhibitory fraction such as 20% or 25%, exact rounded counts, weight signs, synaptic time constants, stimulus onset distributions, and cross-area delays are simulation assumptions until independently constrained. Synthetic E/I labels must never be presented as inferred labels of the actual recorded units. With only ~10 cells per area, use multiple random graphs/seeds and check that a conclusion is not produced by one finite-size burst or one inhibitory cell. A larger latent reservoir followed by subsampling is a later robustness model, not required for a transparent first prototype.

LIF/AdEx would be more appropriate if the scientific target explicitly requires membrane integration or adaptation mechanisms. The current exports do not identify membrane potential, capacitance, thresholds, synaptic currents, E/I cell types, or unobserved presynaptic inputs. Therefore an LIF model calibrated to firing rates would still be a plausible generative scenario rather than reconstruction of each recorded cell. Adding these parameters now does not make the inference more biological by itself.

## Minimum falsifiable scenario comparisons

Use a factorial design, not just one fitted simulation:

1. Stimulus plus private noise; no common drive and no cross-area links.
2. Shared slow offset only; directed coupling exactly zero.
3. Shared fast input only, potentially reaching the two areas at different latencies; directed coupling exactly zero.
4. Directed V3A-to-CIP coupling without shared drive; reverse and bidirectional versions as sensitivities.
5. Shared drive and directed coupling together.

Keep marginal rates and, as feasible, event-locked PSTHs comparable across scenarios. Otherwise different apparent predictability may simply reflect different spike counts. Reuse random seeds/common noise when making paired scenario comparisons, then repeat across seeds. Vary onset, duration and interstimulus interval explicitly; the same physical stimulus need not imply independent externally manipulated input to each cortical area. Separate **visual input latency**, **synaptic/kernel delay**, and **slow export-block order**. The point of the scenarios is to show whether the empirical analysis can distinguish these known generating mechanisms under sparse observation.

For empirical calibration, report training/fit statistics separately from validation. Matching empirical rates/PSTHs on all available data is descriptive calibration, not held-out prediction. Any source-unit history used to forecast target intensity must be causally available at the prediction time. Concurrent responses and future test spikes cannot be called forecasting predictors. Repeat-held-out trials/blocks, with preprocessing and regularization fit on training data only, are necessary for actual prediction claims.

## Useful evaluation

- Generative checks: per-unit mean rate and PSTH, refractory violations, ISI distribution/CV, spike-count variability, autocorrelograms and cross-correlograms, condition-adjusted cross-area population correlation, dependence on count-bin width. Inspect runaway bursts and numerical dt sensitivity.
- Mechanism-recovery checks: apply the same lag/correlation or prediction method to all known-ground-truth scenarios. Estimate false positive cross-area coupling under shared-only simulations and sensitivity versus planted link/delay strength. Thin/subsample the simulated network to the actual recorded population sizes.
- Prediction benchmark: (a) stimulus + self-history; (b) add slow baseline/shared factor; (c) add delayed other-area history; (d) full model. Use held-out point-process log likelihood/deviance or information gain per spike, and calibration diagnostics. ROC/AUC may be secondary but is not percent spike-time accuracy and should not stand alone for rare events. Use held-out time-rescaling diagnostics where appropriate, and assess residual cross-dependence, not only individual-neuron fit.
- Keep repeated simulation realizations, confidence intervals, sensitivity to graph/seed and nuisance structure. A good-looking single raster or matching a single correlation does not identify the generating mechanism.

## Primary sources and their narrow relevance

### Point-process prediction and hidden input

**Truccolo W, Eden UT, Fellows MR, Donoghue JP, Brown EN (2005). A Point Process Framework for Relating Neural Spiking Activity to Spiking History, Neural Ensemble, and Extrinsic Covariate Effects. J Neurophysiol 93:1074–1089.** DOI [10.1152/jn.00697.2004](https://doi.org/10.1152/jn.00697.2004). [Author-article PDF](https://courses.cs.washington.edu/courses/cse528/13sp/truccolo05.pdf).

This is the direct framework: conditional intensity can incorporate a cell's own history, other recorded cells' histories, and external stimulus/behavior covariates using point-process likelihood. Supports a probabilistic prediction baseline and nested covariate comparisons. It does not make fitted coupling equal anatomical synapses.

**Truccolo W, Hochberg LR, Donoghue JP (2010). Collective dynamics in human and monkey sensorimotor cortex: predicting single neuron spikes. Nat Neurosci 13:105–111.** DOI [10.1038/nn.2455](https://doi.org/10.1038/nn.2455). [PubMed](https://pubmed.ncbi.nlm.nih.gov/19966837/).

Empirical precedent for predicting single-cell spiking probabilities from local and other-area ensemble histories. Their observed ensembles were approximately 20–200 cells; that scale does not establish comparable accuracy for this project's 6–13 per area. Their spike prediction is probabilistic and evaluated with discrimination/information measures, not exact deterministic spike replay.

**Pillow JW et al. (2008). Spatio-temporal correlations and visual signalling in a complete neuronal population. Nature 454:995–999.** DOI [10.1038/nature07140](https://doi.org/10.1038/nature07140). [PubMed](https://pubmed.ncbi.nlm.nih.gov/18650810/).

Coupled point-process encoding models captured stimulus dependence and spatiotemporal population correlations in primate retina. Appropriate methodology precedent, not evidence that the same model class or parameters have already been validated for CIP/V3A.

**Vidne M et al. (2012). Modeling the impact of common noise inputs on the network activity of retinal ganglion cells. J Comput Neurosci 33:97–121.** DOI [10.1007/s10827-011-0376-2](https://doi.org/10.1007/s10827-011-0376-2). [PubMed](https://pubmed.ncbi.nlm.nih.gov/22203465/).

Explicit common-noise modeling offers a primary precedent for including latent/common input separately from pairwise direct coupling. Its retinal setting does not resolve the source of slow offsets in the present data.

**Brinkman BAW, Rieke F, Shea-Brown E, Buice MA (2018). Predicting how and when hidden neurons skew measured synaptic interactions. PLoS Comput Biol 14:e1006490.** DOI [10.1371/journal.pcbi.1006490](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006490).

Shows how observed effective interactions combine direct interactions with paths through unobserved neurons. This motivates explicit hidden-drive scenarios and forbids interpreting a fitted delayed interaction as uniquely recovered anatomical connectivity under sparse recording.

**Brown EN, Barbieri R, Ventura V, Kass RE, Frank LM (2002). The time-rescaling theorem and its application to neural spike train data analysis. Neural Comput 14:325–346.** DOI [10.1162/08997660252741149](https://doi.org/10.1162/08997660252741149). [PubMed](https://pubmed.ncbi.nlm.nih.gov/11802915/).

Standard conditional-intensity goodness-of-fit foundation. Individual-neuron time-rescaling checks should be supplemented by checking population dependence and held-out prediction.

### Biophysical alternative

**Brunel N (2000). Dynamics of sparsely connected networks of excitatory and inhibitory spiking neurons. J Comput Neurosci 8:183–208.** DOI [10.1023/A:1008925309027](https://doi.org/10.1023/A:1008925309027). [PubMed](https://pubmed.ncbi.nlm.nih.gov/10809012/), [paper PDF](https://web.njit.edu/~horacio/AdvancedCompNeuro/downloads/Brunel_JCompNeurosci-2000.pdf).

Canonical sparse recurrent E/I integrate-and-fire model demonstrating asynchronous irregular and synchronous/oscillatory regimes, with external drive and E/I balance affecting regime. Includes finite-size considerations. Supports an optional mechanism-oriented network; it does not validate a ~10-neuron circuit as the anatomical network that generated these exports.

**Brette R, Gerstner W (2005). Adaptive exponential integrate-and-fire model as an effective description of neuronal activity. J Neurophysiol 94:3637–3642.** DOI [10.1152/jn.00686.2005](https://doi.org/10.1152/jn.00686.2005). [PubMed](https://pubmed.ncbi.nlm.nih.gov/16014787/).

Two-dimensional model combining exponential spike initiation with adaptation. Their parameter estimation used electrophysiological current-injection protocols and their precise spike timing result used known injected conductances in a detailed model. That result must not be transferred to sparse extracellular recordings with unknown inputs.

**Azhar F, Anderson WS (2012). Predicting single-neuron activity in locally connected networks. Neural Comput 24:2655–2677.** DOI [10.1162/NECO_a_00343](https://doi.org/10.1162/NECO_a_00343). [PubMed](https://pubmed.ncbi.nlm.nih.gov/22845824/).

Illustrates a useful separation: generate spikes in a large biophysical cortical network, then test a point-process predictor on small sampled ensembles. It used a 65,536-cell network and sampled 20/40 pyramidal cells. It is a precedent for mechanism-recovery simulation, not a recommendation that a large model is necessary for the first prototype.

### CIP/V3A latency, anatomy, electrode geometry

**Doudlah R, Chang T-Y, Thompson LW, Kim B, Sunkara A, Rosenberg A (2022). Parallel processing, hierarchical transformations, and sensorimotor associations along the 'where' pathway. eLife 11:e78712.** [Paper](https://elifesciences.org/articles/78712), DOI [10.7554/eLife.78712](https://doi.org/10.7554/eLife.78712).

Reports median visual onset latencies V3A=46 ms and CIP=52 ms; these are population response-onset summaries, **not a measurement of a 6-ms axonal delay between a recorded unit pair**. Methods used linear probes with four/eight tetrodes, 300-μm tetrode separation and 25-μm contact spacing within tetrodes. These are useful literature priors to compare with empirical PSTHs, not proof of the geometry or delay of the present recordings. Published recording sessions were not this project's verified simultaneous-pair experiment.

**Nakamura H et al. (2001). From Three-Dimensional Space Vision to Prehensile Hand Movements: The Lateral Intraparietal Area Links the Area V3A and the Anterior Intraparietal Area in Macaques. J Neurosci 21:8174–8187.** DOI [10.1523/JNEUROSCI.21-20-08174.2001](https://doi.org/10.1523/JNEUROSCI.21-20-08174.2001). [Full PDF](https://www.jneurosci.org/content/jneuro/21/20/8174.full.pdf).

Tracer evidence establishes V3A input to 3D-responsive posterior LIP and overlap with LIP output toward AIP; later literature relates that caudal territory to CIP. The original paper calls it posterior LIP. Use care with nomenclature and do not cite it as direct proof of the precise unit-pair links, conduction path lengths, or bidirectional weights in this dataset.

**Mechler F, Victor JD, Ohiorhenuan I, Schmid AM, Hu Q (2011). Three-dimensional localization of neurons in cortical tetrode recordings. J Neurophysiol 106:828–848.** DOI [10.1152/jn.00515.2010](https://doi.org/10.1152/jn.00515.2010). [PubMed](https://pubmed.ncbi.nlm.nih.gov/21613581/).

Demonstrates that neuron localization requires waveform spatial variation, measured probe geometry, and a tissue/source model; half of their sample was within ~100 μm and 95% within ~130 μm of the tip. Those values are experiment/probe dependent. Tetrode pitch is therefore not exact neuron-to-neuron separation, certainly not interareal axonal path length. This project's missing waveform localization, insertion orientation, and full contact map prevent converting 300 μm into cortical layer or conduction-delay ground truth.

## Scope of the defensible conclusion

A prototype can establish: under specified sparse-sampling conditions, shared slow/fast input and directed coupling generate distinguishable or indistinguishable statistical signatures, and the chosen predictor detects some planted effects at a measured false positive rate. It cannot establish that the real CIP/V3A system uses a particular simulated wiring merely because rates/PSTHs/correlations are matched. Calibrating to all available empirical data is descriptive; held-out real-data intensity prediction requires a separate validated estimation stage.
