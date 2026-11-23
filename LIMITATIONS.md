# Limitations

Offline benchmark on retrospective data. Nothing here is a diagnostic or a prediction for an individual patient.

## Model

- The 82 regions have no substantia nigra, brainstem or ventral diencephalon region (`ventraldc` is dropped on purpose).
- Model A has no seed region: each patient starts from their own first scan. The striatum can only show up in the separate seed scan (`seed_scan.py`).
- The model does not conserve burden: the growth term adds it. Only the learned neural correction is conservative.
- On real AD (full 544 cohort, held out, t>0) the connectome term alone adds almost nothing over persistence (NDM +0.11%) while FKPP adds +3.53%. The forecast may rest on local growth rather than spread along the connectome. The k = 0 ablation is planned to check this.
- Optimizer precision at these effect sizes (Adam, learning rate 0.01, linear k and a) has not been checked yet.
- Clipping burden at 0 makes zero regions free points for persistence and biases the fitted speed; a clipped-noise test already reports the bias.

## What "transfer" means

- The success rule compares a frozen AD spreading shape plus one PD speed against persistence. A synthetic disease that follows a different rule (k 0.50, a 1.00 against AD k 0.80, a 0.70) also returns "transfer" under this rule. The rule does not show the two diseases share a rule. The refit-ceiling gap and the a/k comparison are the readouts that separate them.
- The bootstrap confidence interval resamples PD test patients only, with k, a and c held fixed. It is conditional on the fits and on one seed-42 split.
- The per-patient speed arm restarts its forecast from the second scan and is compared with that scan carried forward. The primary arm still starts from the first scan.

## Data

- The cohorts are on different scales: OASIS-3 is a plain z-score; ADNI is adjusted for age at scan, sex and field strength; PPMI is adjusted for age at scan and sex with no scanner term. Both ADNI and PPMI therefore remove healthy aging from each trajectory the same way. The age slope is estimated across controls of different ages (cross-sectional), so it only approximates the aging rate within a person.
- No harmonisation between cohorts. No intracranial volume correction unless `--icv` is used, and `--icv` currently adjusts every region.
- PPMI has no scan dates. Time is age at visit minus the earliest retained scan age, and visit order is reconstructed from the data. The precision of age at visit is checked with `prep_ppmi.py --check-age-precision`.
- There is no stage or duration filter on PPMI unless `--pd-max-years` is used with `--mode transfer`.
- The distance-only null and the spin test are not built (no region centroids or surface coordinates in config).
- The stage-matched ADNI cohort (884 patients) is a different cohort from the full one (544), not a subset: it adds MCI patients and keeps only early AD scans. Cross-cohort differences in held-out persistence error are not controlled comparisons.

## Status

PPMI loading (`prep_ppmi.py`) has never been run on real PPMI files and the transfer analysis has not been run on real PD data.
