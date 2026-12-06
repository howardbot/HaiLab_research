# Manuscript preparation package

Current status: exploratory single-monkey working draft; not submission-ready. The user reports these data are unpublished and that no additional recordings are available. Consult `study_metadata.json` and `submission_readiness_zh.md` for unresolved facts.

Primary document: `manuscript_draft.md`. Evidence audit: `literature_and_claims.md`. References: `references.bib`.

## Reproduce

From the project root, with Python, NumPy, SciPy and Matplotlib installed:

```bash
python analysis/paired_area_followup.py
python analysis/test_publication_validation.py
python analysis/publication_validation.py
python analysis/tuning_shared_variability.py
python analysis/population_prediction.py
python analysis/control_sensitivity.py
```

Validated runtime: Python in `/opt/homebrew/Caskroom/miniforge/base/envs/HatLab/bin/python`, NumPy 2.4.4, SciPy 1.17.1, Matplotlib 3.10.9. The numerical tests require only the same runtime. Both analysis scripts use project-relative data locations resolved from their own file paths. No network is needed to rerun the analyses. Rerunning overwrites the corresponding derived outputs, not raw data. The Markdown manuscript and narrative reports are manually curated and must be reconciled if code or data change.

`results/paired_area_followup/` contains initial controlled analyses, event-aligned curves and sensitivity tables. `results/publication_validation/` contains nuisance-refitted confidence intervals, block-wild null sensitivities, internal prediction results, all-recording contrasts, QC and manuscript-format graphics. Each run writes raw-file SHA-256 fingerprints and reproducibility metadata. The earlier shift test and newer wild test remain separate outputs; a more favorable p-value does not supersede an unfavorable one.

The original data and existing unrelated scripts were not edited. Figures are exported in PNG, SVG and PDF where provided. They contain exploratory results and must not be represented as independently replicated or journal-accepted findings.

2026-09-28 follow-up: `results/tuning_shared_variability/report_zh.md` documents the disjoint-trial tuning-similarity/shared-variability analysis. Three recordings show weak positive associations and one a negative association; none passes four-recording BH correction under the exploratory neuron-label permutation reference. This does not establish tuning-organized inter-area shared variability. The signed tuning estimates remain subject to noise attenuation. Reproduce numerical checks with `python -m unittest discover -s analysis -p 'test_*.py'`.

2026-09-28 population follow-up: `results/population_prediction/report_zh.md` documents nested held-out reduced-rank prediction and a behavior-event audit. Population patterns do not consistently outperform source population means across recordings. EID 190 minus 120 is computable for all trials, but includes intervals as short as 10 ms; event interpretation and choice/outcome decoding need confirmation before behavioral inference. Eight numerical checks now pass. Neither follow-up establishes causal direction or submission readiness.

Subsequent methods audit: `publication/methods_audit_2026-09-28.md` narrows that negative conclusion to fully controlled residuals. In `results/control_sensitivity/report_zh.md`, recordings 2 and 3 show 3.6–5.0% extra prediction gain from population patterns when only stimulus conditions are controlled; the gain disappears after drift control. This is sensitivity to slow components, not evidence of causal communication. Twelve numerical checks pass. Conditional detection simulations retain an empirical source-mean background in `results/prediction_detectability_mean_background/report_zh.md`; the simpler independent-background scenario remains in `results/prediction_detectability/`.

Reproduce the primary semi-synthetic sensitivity and its independent null calibration with the same environment setting for both commands:

```bash
HAILAB_SIM_BACKGROUND=mean OPENBLAS_NUM_THREADS=1 python analysis/prediction_detectability.py
HAILAB_SIM_BACKGROUND=mean OPENBLAS_NUM_THREADS=1 python analysis/recalibrate_detectability.py
```

These simulations do not establish upper bounds on real coupling, and they do not calibrate the separate tuning/noise association analysis. The 100-draw pilot and enlarged calibration are both retained; calibration is not repeatedly adjusted to obtain a desired result.

2026-09-29 source audit: `results/slow_component_diagnostics/report_zh.md` integrates `slow_metadata_audit` and `slow_unit_qc`. All event times are trial-relative; raw counters show fixed-distance blocks and complete condition rounds, but actual acquisition chronology is not independently established. In pair 3, baseline and stimulus rates increase similarly across export groups and this remains after omitting all units with negative singletons in a labeled sensitivity. This narrows the phenomenon to activity already present before the stimulus, without distinguishing physiology from task history or recording instability. Thirteen numerical checks pass. Earlier references to slow drift and temporal CV should be understood as **export-order** analyses until chronology is confirmed.

2026-10-21 plan B: `results/shared_offset_diagnostics/report_zh.md` (plan in `analysis_plan.md`, written before running). In CIP_3/V3A_1 the slow component is an almost flat offset in both areas (shape fraction 6–8%), the two areas' block paths match (r = 0.98, exact p = 1/40,320), and removing block means along one late-minus-early direction per area lowers the condition-adjusted population correlation from 0.524 to 0.177, the same as removing all block means (0.180); random directions leave 0.471. CIP_2/V3A_2 shows the same one-direction removal result but a larger CIP shape component and a non-significant path match; CIP_1/V3A_3 does not share a path. Block-to-block differences are not correlated in any pair. The unit-pair readout's prediction is not met under the pre-specified 0.10 interpretability rule, which was set on the population-mean scale. This describes the structure of the slow component in export order; it does not separate shared physiology from shared hardware or task history. Twenty-one numerical checks pass.

2026-12-05 PI brief: `publication/pi_brief_2026-12-05.md` with `results/pi_brief_2026-12/brief_figure.{png,pdf,svg}` (`analysis/pi_brief_figure.py`). It adds the held-out-validated network model (`simulation_network/convergence_report_zh.md`), the structure recovery test, and the pre-specified lag-asymmetry test (`simulation_network/convergence_protocol_zh.md` §7) to the 28 November near-zero-lag evidence. Exploratory, single animal; directional statements are lead/lag, not projection.
