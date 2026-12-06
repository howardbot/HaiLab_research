# Literature and claim audit

Targeted literature search performed 2026-09-14. This is not a systematic review. Search coverage does not establish that a finding is first or unique. User reports the present data have not been published; resemblance to a published task does not establish common provenance.

| Primary source | Relevant finding | Consequence for the present manuscript |
|---|---|---|
| Elmore et al., 2019, [Choice-Related Activity during Visual Slant Discrimination in Macaque CIP But Not V3A](https://pmc.ncbi.nlm.nih.gov/articles/PMC6437654/), DOI 10.1523/ENEURO.0248-18.2019 | Compared surface-orientation sensitivity and choice-related signals in the two areas. | A general claim that the areas differ in choice-related activity is already established in a particular task. Event-locked rate changes in our exports are not equivalent to choice selectivity. |
| Doudlah et al., 2022, [Parallel processing, hierarchical transformations, and sensorimotor associations along the ‘where’ pathway](https://elifesciences.org/articles/78712), DOI 10.7554/eLife.78712 | Examined visual, choice and saccade representations; its noise-correlation analysis used simultaneous pairs on the same tetrode within each area. | Across-area, trial-matched population prediction is a distinct analysis target, but broader novelty remains unproven. Published within-area correlations cannot be used as a numerical benchmark for our across-area population statistic. |
| Zhu et al., 2024, [Differential clustering of visual and choice- and saccade-related activity in macaque V3A and CIP](https://rosenberg.neuro.wisc.edu/wp-content/uploads/sites/308/2024/04/ZhuKimDoudlahChangRosenberg2024.pdf), DOI 10.1152/jn.00285.2023 | Reported domain-specific local functional clustering in V3A and CIP. | Correlation graphs and tetrode grouping alone are insufficient novelty; anatomy cannot be inferred from electrode numbering. |
| Cowley et al., 2020, [Slow Drift of Neural Activity as a Signature of Impulsivity in Macaque Visual and Prefrontal Cortex](https://repository.cshl.edu/id/eprint/41559/), DOI 10.1016/j.neuron.2020.07.021 | Studied slow population fluctuations and behavioral state in other cortical regions. | Slow shared drift is not automatically recording artifact and not, by itself, a new phenomenon. Its biological source cannot be identified here without behavioral/recording-state information. |

## Claim decisions after publication-stage validation

| Candidate claim | Decision | Evidence / missing evidence |
|---|---|---|
| Cross-area population covariation persists after specified controls in this animal | Supported as a descriptive, exploratory claim | Residual r = 0.064–0.215; strongest pair stable across controls; uncertainty and test dependence must be shown. |
| Another area's concurrent activity adds modest prediction on held-out trials | Supported for aggregate internal CV estimates | Relative prediction-error reduction 0.49–3.47%; some folds negative; no untouched replication. This is concurrent prediction, not forecasting. |
| Strong cross-area correlation is unaffected by slow drift | Contradicted | CIP_3/V3A_1 changes from 0.525 after condition adjustment to 0.150 after full adjustment. |
| CIP generally increases more than V3A during stimulus or choice epochs | Unsupported | Direction reverses in two of four recording pairs for both contrasts; independent-recording sensitivity p = 0.75. |
| V3A has no early visual response | Contradicted | An onset transient is visible in the event-aligned time course; averaging obscures it. |
| Choice coding or motor causality is established | Unsupported | Choice direction unverified; choice onset is distinct from actual saccade onset; later windows overlap reward. |
| Functional or synaptic connections have an identified direction | Unsupported | No intervention, validated directed model, or anatomical depth information. |
| These data establish an animal-population effect | Unsupported | One animal; independent recording dates and persistent unit identities unknown. |
| The pipeline is a novel statistical method | Unsupported | It uses established regression, block resampling and cross-validation. |

## Publication positioning

The defensible working framing is an exploratory single-animal simultaneous-recording study, emphasizing the separation of slow covariation from modest residual cross-area prediction. A journal-ready contribution needs a sharper biological question and verified acquisition/task details. Do not present an isolated favorable recording as a universal regional difference.

eNeuro explicitly considers original observational work, but requires useful scientific importance; the journal's openness to null/confirmation studies does not make this dataset a replication or guarantee suitability. A presubmission inquiry could be considered after the missing study details are supplied. [Official scope](https://www.eneuro.org/content/overview), [article types](https://www.eneuro.org/content/general-information), [author FAQ](https://www.eneuro.org/authors/faq).

Journal of Neurophysiology is a field-relevant candidate for eventual assessment, given the subject matter and the existing 2024 article above. Its article-type page describes research submissions and novel analyses of source data; fit and acceptance remain editorial decisions. [Official article types](https://journals.physiology.org/jn/article-types). The full page could not be retrieved (403); no detailed formatting or eligibility claim is inferred from it.

No journal is selected yet. Do not characterize this as a Registered Report: the data and outcomes were already inspected. Do not characterize it as Negative Results or Confirmation solely because some contrasts fail to generalize. No presubmission email has been sent.
