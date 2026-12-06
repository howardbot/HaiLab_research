# Independent trial-statistics audit of calibrated prototype

2026-11-09. Sources: current `results/simulation_network/real_comparison/*_example_spikes.npz` and fold0 fit files, plus original MAT spikes. Fold0 test groups are raw export groups 0 and 4; training groups are 1,2,3,5,6,7. The saved simulation is calibrated temporal-drive, realization0, two repeats for each of96 conditions.

## Definitions and limitations

- All count/correlation/ISI summaries use [0,500) ms relative to EID118. Train uses all six observed training groups; test uses two held-out groups.
- Group×condition cells receive equal weight. Pair4 training has578raw rows but576weighted cells; its two duplicate cells are averaged before variance/correlation. Other training samples have576raw rows; test has192.
- Conditional Fano per unit is mean(condition sample variance)/mean(condition mean count), with unbiased sample variance within each condition. This is not the average of individual condition Fano ratios. Counts are not detrended before these Fano summaries, so slow group changes contribute. Two-repeat test estimates remain very noisy.
- Correlation uses equal-unit population means. Condition-only and condition+group columns below fit nuisance on their own displayed subset and are descriptive checks; the train columns can serve as training-only calibration targets. Test nuisance fitting is not held-out prediction.
- A separate column applies REAL TRAIN condition means unchanged to real and simulated test responses, without fitting test responses. In simulation it includes mismatched conditional tuning as well as residual covariance; it is not a pure noise-correlation estimate. Separately generated simulation-training means would be required for that interpretation.
- ISIs are formed separately inside every trial/unit. Interval CV pools these within-trial intervals per unit without adding cross-trial intervals; mean-trial CV first computes CV within each eligible trial (>=2intervals). Both can reflect the nonstationary onset response and are not stationary-renewal estimates. Strict threshold comparisons allow1e-12s floating tolerance.

## Population count correlations

| Pair | Sample | Rows / weighted cells | Condition r | Condition+group r | Fixed real-train condition means r |
|---|---|---:|---:|---:|---:|
| CIP_1/V3A_3 | real_train6 | 576 / 576 | 0.087 | 0.177 | 0.087 |
| CIP_1/V3A_3 | real_test2 | 192 / 192 | 0.476 | 0.299 | 0.405 |
| CIP_1/V3A_3 | sim_test2 | 192 / 192 | 0.304 | 0.402 | 0.155 |
| CIP_2/V3A_2 | real_train6 | 576 / 576 | 0.193 | 0.051 | 0.193 |
| CIP_2/V3A_2 | real_test2 | 192 / 192 | -0.005 | -0.045 | 0.063 |
| CIP_2/V3A_2 | sim_test2 | 192 / 192 | 0.412 | 0.415 | -0.188 |
| CIP_3/V3A_1 | real_train6 | 576 / 576 | 0.449 | 0.166 | 0.449 |
| CIP_3/V3A_1 | real_test2 | 192 / 192 | 0.699 | 0.166 | 0.525 |
| CIP_3/V3A_1 | sim_test2 | 192 / 192 | 0.753 | 0.552 | 0.473 |
| CIP_4/V3A_4 | real_train6 | 578 / 576 | 0.113 | 0.085 | 0.113 |
| CIP_4/V3A_4 | real_test2 | 192 / 192 | 0.087 | 0.102 | 0.114 |
| CIP_4/V3A_4 | sim_test2 | 192 / 192 | 0.447 | 0.432 | 0.368 |

## Unit count variability

| Area | Sample | Conditional Fano median [min,max] | Median count/500ms | Approx. private-gain CV |
|---|---|---:|---:|---:|
| CIP_1 | real_train6 | 1.365 [1.038,1.649] | 13.78 | 0.177 |
| V3A_3 | real_train6 | 1.297 [1.116,3.606] | 5.25 | 0.251 |
| CIP_1 | real_test2 | 1.730 [1.171,2.740] | 15.92 | 0.208 |
| V3A_3 | real_test2 | 1.361 [1.013,3.500] | 5.79 | 0.254 |
| CIP_1 | sim_test2 | 1.010 [0.785,1.501] | 14.93 | 0.073 |
| V3A_3 | sim_test2 | 1.257 [0.967,1.475] | 5.30 | 0.231 |
| CIP_2 | real_train6 | 2.393 [1.373,4.949] | 17.59 | 0.256 |
| V3A_2 | real_train6 | 2.399 [1.080,4.143] | 8.12 | 0.417 |
| CIP_2 | real_test2 | 2.454 [1.207,6.329] | 17.19 | 0.297 |
| V3A_2 | real_test2 | 2.410 [1.188,5.422] | 7.88 | 0.463 |
| CIP_2 | sim_test2 | 1.066 [0.766,1.710] | 17.33 | 0.042 |
| V3A_2 | sim_test2 | 1.170 [0.765,1.628] | 8.44 | 0.171 |
| CIP_3 | real_train6 | 1.985 [1.056,4.405] | 13.04 | 0.351 |
| V3A_1 | real_train6 | 1.931 [0.902,5.390] | 19.14 | 0.204 |
| CIP_3 | real_test2 | 1.972 [1.553,6.154] | 11.77 | 0.318 |
| V3A_1 | real_test2 | 3.123 [0.974,11.778] | 18.06 | 0.309 |
| CIP_3 | sim_test2 | 1.392 [1.037,1.605] | 12.46 | 0.168 |
| V3A_1 | sim_test2 | 1.298 [0.741,4.595] | 17.44 | 0.136 |
| CIP_4 | real_train6 | 1.160 [0.991,1.799] | 4.31 | 0.224 |
| V3A_4 | real_train6 | 1.305 [1.005,2.163] | 5.73 | 0.254 |
| CIP_4 | real_test2 | 1.297 [0.865,2.618] | 4.01 | 0.308 |
| V3A_4 | real_test2 | 1.464 [0.930,1.805] | 5.98 | 0.245 |
| CIP_4 | sim_test2 | 1.204 [1.015,1.593] | 4.25 | 0.202 |
| V3A_4 | sim_test2 | 1.189 [0.985,1.730] | 5.82 | 0.193 |

The gain-CV column is only a rough Poisson-mixture scale estimate, sqrt(max(Fano−1,0)/mean count), before accounting for refractory effects, existing latent drive, group trends, or coupling; it is not a fitted parameter or identified biological state.

## Within-trial ISI distribution

| Area | Sample | ISI count | Unit-median pooled ISI CV | Unit-median mean-trial CV | <1ms % | <2ms % | <5ms % | <10ms % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CIP_1 | real_train6 | 55939 | 1.205 | 1.031 | 0.000 | 3.001 | 18.038 | 36.745 |
| V3A_3 | real_train6 | 17142 | 1.134 | 0.956 | 0.006 | 4.171 | 14.106 | 25.825 |
| CIP_1 | real_test2 | 20974 | 1.240 | 1.085 | 0.000 | 3.290 | 19.353 | 39.477 |
| V3A_3 | real_test2 | 6030 | 1.137 | 0.974 | 0.000 | 4.428 | 14.395 | 26.484 |
| CIP_1 | sim_test2 | 19310 | 1.084 | 1.008 | 0.000 | 0.000 | 13.532 | 30.601 |
| V3A_3 | sim_test2 | 5720 | 1.098 | 0.934 | 0.000 | 0.000 | 7.955 | 18.776 |
| CIP_2 | real_train6 | 116181 | 1.313 | 1.073 | 0.019 | 7.283 | 29.911 | 51.564 |
| V3A_2 | real_train6 | 62428 | 1.284 | 1.049 | 0.008 | 4.328 | 21.321 | 39.548 |
| CIP_2 | real_test2 | 36201 | 1.285 | 1.083 | 0.011 | 7.433 | 30.596 | 51.305 |
| V3A_2 | real_test2 | 19955 | 1.297 | 1.059 | 0.025 | 4.320 | 21.664 | 39.880 |
| CIP_2 | sim_test2 | 39212 | 1.058 | 0.977 | 0.000 | 0.000 | 21.226 | 43.811 |
| V3A_2 | sim_test2 | 22259 | 1.082 | 0.971 | 0.000 | 0.000 | 11.663 | 26.870 |
| CIP_3 | real_train6 | 51146 | 1.119 | 0.991 | 0.002 | 3.294 | 15.641 | 31.267 |
| V3A_1 | real_train6 | 141386 | 1.178 | 1.015 | 0.008 | 6.343 | 26.651 | 46.514 |
| CIP_3 | real_test2 | 14359 | 1.149 | 1.020 | 0.000 | 2.890 | 14.193 | 28.790 |
| V3A_1 | real_test2 | 42998 | 1.236 | 1.031 | 0.007 | 5.789 | 26.127 | 45.923 |
| CIP_3 | sim_test2 | 16047 | 1.036 | 0.958 | 0.000 | 0.000 | 10.706 | 25.382 |
| V3A_1 | sim_test2 | 45718 | 1.059 | 0.952 | 0.000 | 0.000 | 18.446 | 39.481 |
| CIP_4 | real_train6 | 13536 | 0.954 | 0.845 | 0.000 | 1.012 | 6.423 | 14.177 |
| V3A_4 | real_train6 | 27306 | 1.055 | 0.934 | 0.004 | 2.173 | 11.146 | 21.312 |
| CIP_4 | real_test2 | 4032 | 0.986 | 0.852 | 0.000 | 0.769 | 6.448 | 13.666 |
| V3A_4 | real_test2 | 8887 | 1.025 | 0.924 | 0.000 | 2.374 | 12.366 | 23.011 |
| CIP_4 | sim_test2 | 4361 | 1.020 | 0.888 | 0.000 | 0.000 | 4.838 | 13.093 |
| V3A_4 | sim_test2 | 9324 | 1.061 | 0.942 | 0.000 | 0.000 | 6.939 | 17.310 |

## Main remaining model mismatch

Population mean PSTH calibration alone has not matched trial variability or cross-area dependence. The saved simulation has larger condition+group residual correlation than real training in all four pairs, especially pair2, and substantially smaller conditional Fano in pairs2/3. This combination argues for reducing shared/cross-area variation while increasing area-private or unit-private trial variability, rather than increasing a single common drive.

A candidate grid should include zero/reduced cross-area coupling as well as reduced shared fast drive; fixed coupling may create a covariance floor above pair2 training r≈0.05. The rough gain scale is heterogeneous, so one global gain level may underfit low-rate, high-Fano units. Candidate choice and PSTH compensation must use training blocks only.

The hard2ms refractory in the current generator can remove short intervals present in real spikes. Even small real1–2ms fractions can matter for onset bursts; compare alongside waveform/sorting uncertainty and do not solve a short-ISI mismatch by labeling recorded units inhibitory. No test result should be reused to select a winning candidate.

Reusable helpers: `analysis/simulation_statistics.py`; synthetic checks: `analysis/test_simulation_statistics.py`. Only these two analysis files and this temporary report were written.
