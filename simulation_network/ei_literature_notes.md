# E/I composition priors for a small V3A–CIP simulation

Research checked 2026-11-09. These notes distinguish anatomical observations from modeling assumptions. No recorded unit has been assigned an empirical E/I identity.

## Practical conclusion

A targeted primary-literature search did not locate an all-neuron inhibitory fraction measured specifically in macaque V3A or functionally identified CIP. This does not establish that no such measurement exists. The strongest nearby primary anatomical evidence supports **25% inhibitory / 75% excitatory as a defensible initial modeling prior for each area**, rather than a measured V3A or CIP fact. There is no basis here to give the two areas different fixed fractions.

Use 15%, 20%, 25%, and 30% as an analyst-chosen sensitivity grid, not as a published confidence interval. Small networks make these fractions coarse after rounding. Tissue composition also does not determine the composition of an extracellularly recorded sample.

## Closest quantitative primary anatomical evidence

**Hendry SH, Schwark HD, Jones EG, Yan J (1987). Numbers and proportions of GABA-immunoreactive neurons in different areas of monkey cerebral cortex. J Neurosci 7:1503–1519.**

- DOI: [10.1523/JNEUROSCI.07-05-01503.1987](https://doi.org/10.1523/JNEUROSCI.07-05-01503.1987)
- [Primary abstract/full-text entry](https://pmc.ncbi.nlm.nih.gov/articles/PMC6568832/); [primary PDF, Table 5 on printed page 1514](https://www.jneurosci.org/content/jneuro/7/5/1503.full.pdf).
- Species: six normal cynomolgus macaques, *Macaca fascicularis*; Table 5 reports five animals, CM181/183/184/187/189.
- Denominator: total neuronal population in 50-µm-wide columns spanning cortical thickness, rather than all cells or only interneuron-marker-positive cells.

| Anatomical region | GABA-positive percentages, five animal means in Table 5 |
|---|---|
| Parietal area 5 | 24.8, 25.2, 25.4, 24.9, 23.9 |
| Parietal area 7 | 24.2, 24.6, 25.4, 24.9, 24.8 |
| Visual area 18 / V2 | 25.2, 25.4, 24.4, 23.7, 25.3 |

These are approximately 25% across all layers; laminar proportions vary. Area 18 is an extrastriate proxy for V3A; areas 5/7 are parietal proxies for CIP. None is the target area itself. The paper's visual area 17/V1 estimates are lower, so V1 is not an interchangeable proxy.

## Important modern denominator caution

**Kelly JG, García-Marín V, Rudy B, Hawken MJ (2019; online 2018). Densities and laminar distributions of Kv3.1b-, PV-, GABA-, and SMI-32-immunoreactive neurons in macaque area V1. Cerebral Cortex 29:1921–1937.**

- DOI: [10.1093/cercor/bhy072](https://doi.org/10.1093/cercor/bhy072)
- [Primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6458914/).
- V1 only; **not V3A or CIP**. Study tissue included six male *M. fascicularis* and one male *M. mulatta*; the GABA density analysis used a subset, with density profiles averaged across three animals.
- Reported average GABA-positive fraction: **11% of neurons across layers 1–6**; individual depths in layers 2–6 were approximately 6–14%; layer 1 was predominantly GABA-positive.
- Denominator: total neuronal density estimated from DAPI cell density and previously measured layer-specific neuron/all-cell ratios. GABA-positive density was similar to older estimates, but a higher total neuronal density lowered the fraction.

This is evidence that assay/denominator choices and cortical area matter. It does not justify substituting 11% for the unmeasured V3A/CIP fraction.

## Direct V3A marker study does not provide a V3A E/I census

**Brigande AM, Krueger J, Park C, Disney AA (2026). Calcium-binding protein expression cannot serve as a general classifier for GABAergic neurons in the macaque cortex. J Neurosci 46:e0192262026. Published October 21, 2026.**

- DOI: [10.1523/JNEUROSCI.0192-26.2026](https://doi.org/10.1523/JNEUROSCI.0192-26.2026)
- [Final primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13634205/); [PubMed record](https://pubmed.ncbi.nlm.nih.gov/42736024/).
- Rhesus macaque, *M. mulatta*. Immunofluorescence sampled V1, V2, V3, **V3A**, V4, and MT/V5; CIP was not sampled.
- Figure 2 gives 2,041 CBP-immunoreactive profiles in V3A over 12.906 mm². **The denominator is the CBP-positive population, not all neurons**, so these counts cannot yield a V3A inhibitory fraction. GAD1/VGAT co-expression experiments were in V1/V2, not a complete V3A E/I census.
- A substantial fraction of PV/CB/CR-expressing cells was not GABAergic; marker-positive subtype proportions must not be equated with total inhibitory abundance.

The January 2026 preprint has a different title and some updated numbers: [preprint](https://pmc.ncbi.nlm.nih.gov/articles/PMC12873805/), DOI 10.64898/2026.01.26.701495. Prefer the final paper above.

## Why waveform width cannot identify this project's cells

**Vigneswaran G, Kraskov A, Lemon RN (2011). Large identified pyramidal cells in macaque motor and premotor cortex exhibit “thin spikes”: implications for cell type classification. J Neurosci 31:14235–14242.**

- DOI: [10.1523/JNEUROSCI.3142-11.2011](https://doi.org/10.1523/JNEUROSCI.3142-11.2011)
- [Primary paper/abstract](https://pubmed.ncbi.nlm.nih.gov/21976508/).
- Four awake macaques; antidromically identified pyramidal tract neurons: 151 M1 and 54 F5 cells. Trough-to-peak durations ranged **0.15–0.71 ms** with a 300-Hz high-pass filter. Identified excitatory pyramidal cells overlapped the narrow-spike range commonly attributed to interneurons.
- This demonstrates narrow-spiking excitatory cells; it is not itself evidence specifically about broad-spiking inhibitory cells.

**Tamura H, Kaneko H, Kawasaki K, Fujita I (2004). Presumed inhibitory neurons in the macaque inferior temporal cortex: visual response properties and functional interactions with adjacent neurons. J Neurophysiol 91:2782–2796.**

- DOI: [10.1152/jn.01267.2003](https://doi.org/10.1152/jn.01267.2003)
- [Primary paper](https://journals.physiology.org/doi/abs/10.1152/jn.01267.2003); [PubMed](https://pubmed.ncbi.nlm.nih.gov/14711977/).
- Area TE, anesthetized macaques. Cell signs were **presumed from short-latency cross-correlogram linkages**, not molecularly validated. Of 455 cells, 49 were presumed inhibitory, 19 presumed excitatory, and 387 unclassified; these counts are not a tissue E/I fraction.
- Only 8/49 presumed inhibitory cells had widths below 400 µs; the inhibitory and excitatory width distributions overlapped extensively. This supports caution about missing broad-spiking inhibitory cells, with the identification limitation explicit.

## Translating a prior into tiny simulated populations

If a fixed count is required, specify a rounding convention rather than implying the literature gives integer counts. For example, `N_I = floor(0.25*N + 0.5)` and `N_E = N - N_I` gives the following **illustrative model composition**:

| Pair | CIP N / model I | V3A N / model I |
|---|---:|---:|
| CIP_1 / V3A_3 | 9 / 2 | 6 / 2 |
| CIP_2 / V3A_2 | 10 / 3 | 13 / 3 |
| CIP_3 / V3A_1 | 8 / 2 | 13 / 3 |
| CIP_4 / V3A_4 | 7 / 2 | 10 / 3 |

These are assignments to simulated units, not classifications of the recorded neurons. Resample which model units carry inhibitory signs across seeds; report the realized fractions because rounding can move a tiny area well away from 25%. A binomial composition prior is another option if variable counts are desired. Repeat analyses across compositions/connectivity seeds before attributing a simulated result to a mechanism.
