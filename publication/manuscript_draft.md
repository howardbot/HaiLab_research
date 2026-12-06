# Shared population variability between CIP and V3A in a single monkey: an exploratory analysis of simultaneous recordings

Working manuscript, 2026-09-14. Not ready for submission. Acquisition details and ethics information marked below must be verified by the investigators. All analyses are retrospective and exploratory. References are supplied in `references.bib`.

## Abstract

Correlated activity between cortical areas can reflect stimulus tuning, slow changes in recording state, and residual trial-to-trial covariation. We examined these contributions in four paired CIP–V3A recordings from one monkey [species and sex to be verified], comprising 775 matched trials per recording pair and 76 recorded unit entries. We modeled population firing rates during the first 500 ms after stimulus onset using complete stimulus-condition effects, trial-order trends, and prestimulus activity in both areas. Residual cross-area correlations ranged from 0.064 to 0.215. The recording pair with the largest condition-adjusted correlation decreased from 0.525 to 0.150 after additional controls. In contrast, another pair retained a correlation of 0.215, with a 95% interval of 0.112–0.306 from a block bootstrap that refitted the nuisance model. Adding the concurrent population response from the other area reduced aggregate held-out prediction error by 0.49–3.47% relative to a nuisance-only model, although individual folds sometimes showed worse prediction. Stimulus- and choice-onset response contrasts were heterogeneous: CIP showed a larger change than V3A in only two of four recording pairs. These observations identify modest shared population variability after specified controls in this animal, while showing that a prominent regional contrast in one recording does not generalize across the available recordings. The findings do not establish directed interactions, choice selectivity, or generality across animals.

## Significance statement

Simultaneous recordings permit examination of how activity in two cortical areas varies together. In this exploratory single-animal dataset, accounting for stimulus conditions and slow changes in activity substantially altered the apparent strength of cross-area association. A modest association remained and provided a small aggregate improvement in held-out prediction. Regional differences in event-locked activity varied across recordings. These results motivate separating slow covariation, residual association, and recording-specific response differences before interpreting interareal population activity.

## Introduction

Visual and parietal cortical areas participate in representations that link sensory information to behavior. Prior experiments compared CIP and V3A during surface-orientation judgments and reported differences in choice-related activity (Elmore et al., 2019). Subsequent work examined visual, choice and saccade representations using a common experimental framework and quantified noise correlations within each area (Doudlah et al., 2022). Local clustering of response properties has also been characterized (Zhu et al., 2024). These findings establish relevant context, but do not make an event-locked firing-rate contrast equivalent to choice selectivity. [Elmore et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6437654/), [Doudlah et al.](https://elifesciences.org/articles/78712), [Zhu et al.](https://rosenberg.neuro.wisc.edu/wp-content/uploads/sites/308/2024/04/ZhuKimDoudlahChangRosenberg2024.pdf).

Shared population fluctuations require similarly careful interpretation. Changes over the course of a recording can contribute to correlations computed across trials. Slow population drift has been related to behavioral state in other cortical systems (Cowley et al., 2020), making it inappropriate to assume that such drift is necessarily technical noise. [Cowley et al.](https://repository.cshl.edu/id/eprint/41559/).

Here we ask a narrower question: does concurrent population activity in one area remain associated with, and improve internal held-out prediction of, activity in the other area after specified stimulus, drift and baseline controls? We also evaluate whether a striking event-related regional contrast identified during exploration is consistent across all available paired recordings. The study is explicitly restricted to one animal and does not infer connection direction.

## Materials and methods

### Animal, ethics and acquisition

The investigator reports that the data were acquired from one monkey and have not previously been published. Eight MATLAB files contain four simultaneous CIP–V3A recording pairs. Animal species, sex, age, housing, acquisition dates, ethics committee and protocol identifier, recording hardware, sampling rate, area-localization procedure, and spike-sorting methods must be supplied before submission. Whether units could recur across recording pairs has not been established. These omissions cannot be reconstructed reliably from the available exports.

### Data organization and event definitions

The paired files were CIP_1/V3A_3, CIP_2/V3A_2, CIP_3/V3A_1 and CIP_4/V3A_4. Each pair contained 775 trials. Stimulus labels and full event-code/time arrays were identical trial by trial within each pair. Simultaneous acquisition was separately confirmed by the investigator. CIP files contained 9, 10, 8 and 7 unit entries; paired V3A files contained 6, 13, 13 and 10 entries, respectively. We use “unit entries” because stable identity across recordings and waveform isolation have not been verified.

Stimulus fields were slant (0, 20, 40, 60), tilt (eight values separated by 45), and FixDistance (−1, 0, 1). Each recording contained 96 combinations with eight or nine repeats per combination. Angular units and the physical mapping of FixDistance require confirmation from the task protocol. In particular, the experimental interpretation of tilt labels at slant zero must be verified before performing orientation- or choice-tuning analyses.

The local event dictionary labels 118 as stimulus onset, 120 as choice onset, 190 as saccade onset, and 140 as reward onset. Actual stimulus-offset events were not available in the focal records under codes 130/131. Event 120 was therefore not relabeled as verified stimulus offset. Raw choice direction, eye-position traces, and waveform data were not available as verified analysis variables; unvalidated event-code mappings were not inferred.

### Spike extraction and integrity checks

Unit arrays were mapped by tetrode field and unit position. Spike counts used half-open intervals [start, end). A trial contributed only when the full interval was covered by trial-start and trial-end events. Raster and firing-rate calculations did not stretch time to compensate for truncated trials. Limited integrity checks assessed sorted timestamps, duplicates, out-of-bounds values, within-trial interspike intervals and identical arrays across units. These checks are not a substitute for waveform-based isolation metrics.

### Primary population analysis

For each area, the response on each trial was the arithmetic mean of unit firing rates during 0–500 ms after stimulus onset. The control model contained a separate intercept for each of the 96 stimulus combinations, a piecewise-linear function of normalized trial index with internal knots at 0.1 through 0.9, and mean population rates in both areas during −500–0 ms. Pearson correlation was calculated between the two fitted residual series. All four recording pairs were retained, including weaker effects.

As previously specified sensitivity analyses, we considered alternative trial-block drift effects, equal-unit standardization, unit deletion, first/second-half fits, and additional reaction-time/reward covariates. Later behavioral events were used only as descriptive sensitivity controls. Out-of-bounds-value sensitivity analyses were added after the integrity audit detected negative singleton arrays.

### Uncertainty and null sensitivities

Primary interval estimates used 1,000 circular moving-block pairs bootstrap samples with block length 25. The complete control model was refitted in every sample. Integer row weights represented repeated sampled trials, using weighted condition centering followed by weighted continuous-covariate regression. Numerical tests verified equivalence to explicitly resampled design-matrix rows.

A block-wild-sign sensitivity test multiplied one residual series by independent signs within successive 25-trial blocks, reprojected it through the nuisance model, and compared absolute correlations across 1,999 replicates. Benjamini–Hochberg adjustment covered the four tests. This null relies on approximate blockwise sign symmetry and adequate nuisance adjustment. The earlier circular-shift analysis is retained as a separate sensitivity because it relies on different assumptions. These procedures do not remove the consequences of exploratory selection.

### Internal held-out prediction

Successive 25-trial blocks were assigned cyclically to five folds. Each test block and five adjacent trials on either side were excluded from training. The nuisance models and a scalar cross-area coefficient were fitted only on training responses. The coefficient related training residual population responses; test predictions combined the nuisance prediction with the fitted coefficient times the observed other-area response minus its nuisance prediction. All stimulus conditions were represented in each training fold.

We evaluated both statistical prediction directions and report 1 − SSE_full/SSE_control across held-out trials. This is the relative reduction in prediction error compared with the nuisance-only model, not total variance explained, future forecasting, or directed connectivity. The folds provide internal validation after exploration, not an independent confirmation dataset. Fold-specific results are reported alongside aggregate scores.

### Event-related contrasts and replication unit

We compared stimulus-onset 0–200 ms with −200–0 ms, and choice-onset 0–100 ms with −100–0 ms. Each contrast was paired within trial and summarized in every recording pair. We report regional differences by recording rather than treating unit entries or trials as independent animals. An exact four-recording sign-flip sensitivity is conditional on independent recording effects; recording-date independence has not been verified. No animal-population inference is made from these tests.

## Results

### Data integrity supports analysis with an unresolved export convention

The exports contained 2,618,446 timestamp entries across 76 unit entries. No unsorted arrays or duplicate timestamps were detected. However, 127 entries from nine unit entries were negative singletons lying before trial start. Their meaning is unknown: they may encode absent spikes or unavailable unit observations. They were outside every analyzed event window and contributed zero counts under the original extraction. Three exact cross-unit array matches consisted only of these negative values; no matched complete nonempty in-bounds spike train was identified. In-bounds within-trial intervals shorter than 1 ms represented at most 0.0472% of intervals in any unit entry, but waveform isolation remains unverified.

Dropping trials with any out-of-bounds value left correlations of 0.183, 0.071, 0.127 and 0.101 in pair order. Dropping all affected unit entries left 0.244, 0.075, 0.139 and 0.101. The primary estimates are retained, but this sensitivity does not resolve the export semantics or validate unit continuity.

### Residual covariation is modest and sensitive to slow drift

| Recording pair | Residual r | Refitted block-bootstrap 95% interval | Block-wild p | BH q |
|---|---:|---|---:|---:|
| CIP_1 / V3A_3 | 0.215 | 0.112–0.306 | 0.0015 | 0.0060 |
| CIP_2 / V3A_2 | 0.064 | 0.0004–0.120 | 0.0440 | 0.0440 |
| CIP_3 / V3A_1 | 0.150 | 0.052–0.238 | 0.0090 | 0.0180 |
| CIP_4 / V3A_4 | 0.101 | 0.020–0.172 | 0.0280 | 0.0373 |

CIP_3/V3A_1 had a condition-adjusted correlation of 0.525, which fell to 0.163 after drift adjustment and 0.150 after baseline adjustment. CIP_1/V3A_3 changed little, from 0.228 to 0.215. Its first- and second-half estimates were 0.209 and 0.239, and leave-one-unit-out estimates ranged from 0.180 to 0.247.

Evidence for CIP_2/V3A_2 was weaker and null-method dependent: the earlier circular-shift p-value was 0.068, compared with the block-wild p-value of 0.044. We therefore do not describe this recording as robustly significant across methods. Neither the effect nor its uncertainty supports a strong association.

### Concurrent cross-area activity modestly improves internal prediction

| Recording pair | Error reduction when predicting CIP | Error reduction when predicting V3A |
|---|---:|---:|
| CIP_1 / V3A_3 | 3.39% | 3.47% |
| CIP_2 / V3A_2 | 0.49% | 0.56% |
| CIP_3 / V3A_1 | 2.29% | 2.18% |
| CIP_4 / V3A_4 | 0.99% | 0.97% |

Aggregate improvement was positive in all four pairs, but not in every fold. CIP_1/V3A_3, CIP_2/V3A_2 and CIP_4/V3A_4 improved in four of five folds in either prediction direction; CIP_3/V3A_1 improved in three of five. The strongest pair's held-out fold effects ranged from −4.66% to 8.39% across directions. These results indicate a small internally predictive association whose stability is incomplete.

### A focal regional contrast does not generalize across recordings

For CIP_2/V3A_2, the stimulus-onset change was +32.26 Hz in CIP and +2.46 Hz in V3A. Around choice onset the corresponding changes were +19.64 and −1.41 Hz. However, CIP exceeded V3A in only two of four pairs for both event contrasts. CIP-minus-V3A stimulus changes were +6.08, +29.80, −8.04 and −1.59 Hz; choice changes were +7.67, +21.05, −15.45 and −1.22 Hz. The equal-recording average differences were +6.57 and +3.01 Hz, with exact sign-flip p = 0.75 for each under independent-recording assumptions. This does not establish equivalence, but it precludes treating the focal contrast as a consistently signed regional effect.

Event-aligned time courses revealed a brief visual onset response in V3A_2 despite its near-baseline 500-ms average. Later saccade-aligned windows overlapped reward in most completely covered trials, limiting attribution to eye movement alone.

## Discussion

The clearest observation is modest cross-area population covariation that survives specified controls in one animal. Its aggregate predictive contribution is measurable but small. Slow co-fluctuation accounts for much of the initially striking association in one recording pair, while another pair is less sensitive to drift modeling. The alternative quality filters preserve positive correlations, although the negative-singleton export convention remains unresolved.

The contribution of this dataset should not be framed as a general discovery of CIP–V3A response differences. Relevant sensory and behavioral comparisons already exist, and the present event-related regional contrast reverses across recordings. A possible contribution is a carefully documented simultaneous cross-area analysis with transparent separation of slow trends, residual correlation, and internal prediction. A targeted literature search has not established that this contribution is novel enough for publication.

Several limitations constrain interpretation. One animal cannot estimate between-animal variation. Unknown recording dates and possible repeated units limit interpretation of the four pairs as independent replicates. Shared input, eye movements, unmeasured behavioral state, and condition-dependent variability may remain after control. Out-of-bounds singleton semantics and waveform quality need verification. Event timing alone does not establish choice selectivity. Finally, all outcomes were explored before publication-stage validation; resampling and cross-validation do not create an untouched replication sample.

The current evidence supports a focused descriptive account of shared variability in the available recordings. It does not support direct transmission, anatomical direction, a universal regional dissociation, or mechanistic attribution of slow drift. Submission should await verification of acquisition and task provenance, resolution of the export convention, and investigator assessment of the biological contribution.

## Figure legends

**Figure 1. Publication-stage validation.** Panel A: residual population correlation with 95% moving-block pairs-bootstrap intervals; the full nuisance model is refitted in each of 1,000 draws. Panel B: aggregate relative reduction in held-out prediction error after adding the other area's concurrent activity, with training-only response fitting. Panel C: recording-specific CIP-minus-V3A event-related changes. Each point/group represents one recording pair, not an independent animal.

**Supplementary Figure 1. Dependence on nuisance controls.** Population correlations under raw, stimulus-adjusted, drift-adjusted and baseline-adjusted models. The accompanying scatterplot shows residuals for CIP_3/V3A_1.

**Supplementary Figure 2. Slow trial-order variation.** Standardized condition-residual population activity summarized in 25-trial blocks for CIP_3/V3A_1 and CIP_1/V3A_3.

**Supplementary Figure 3. Event-aligned activity in CIP_2/V3A_2.** Twenty-millisecond bins aligned separately to stimulus, choice and actual saccade onset. Lower panels show complete-coverage trial counts; changing late-bin composition must be considered.

## Data, code and declarations

Code and computed tables are prepared locally. Public repository, persistent identifier, data license and access conditions: [to be supplied by the investigators]. No public data release has occurred. The complete available local dataset consists of eight MATLAB files; the investigator reports no additional data available for this project.

Ethics approval, author list and contributions, funding, competing interests, acknowledgments, and any journal-required AI-assistance disclosure: [to be completed and verified by the investigators]. Do not replace these fields with presumed declarations.

## References

Cowley BR, Snyder AC, Acar K, Williamson RC, Yu BM, Smith MA (2020). Slow Drift of Neural Activity as a Signature of Impulsivity in Macaque Visual and Prefrontal Cortex. Neuron 108:551–567.e8. https://doi.org/10.1016/j.neuron.2020.07.021

Doudlah R, Chang TY, Thompson LW, Kim B, Sunkara A, Rosenberg A (2022). Parallel processing, hierarchical transformations, and sensorimotor associations along the ‘where’ pathway. eLife 11:e78712. https://doi.org/10.7554/eLife.78712

Elmore LC, Rosenberg A, DeAngelis GC, Angelaki DE (2019). Choice-Related Activity during Visual Slant Discrimination in Macaque CIP But Not V3A. eNeuro 6:ENEURO.0248-18.2019. https://doi.org/10.1523/ENEURO.0248-18.2019

Zhu Z, Kim B, Doudlah R, Chang TY, Rosenberg A (2024). Differential clustering of visual and choice- and saccade-related activity in macaque V3A and CIP. Journal of Neurophysiology 131:709–722. https://doi.org/10.1152/jn.00285.2023
