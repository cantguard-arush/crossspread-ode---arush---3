# Limitations

Offline benchmark on retrospective data. Nothing here is a diagnostic or a prediction for an individual patient.

## Model

- The 82 regions have no substantia nigra, brainstem or ventral diencephalon region (`ventraldc` is dropped on purpose).
- Model A has no seed region: each patient starts from their own first scan. The striatum can only show up in the separate seed scan (`seed_scan.py`).
- The model does not conserve burden: the growth term adds it. Only the learned neural correction is conservative.
- On real AD (full 544 cohort, held out, t>0) the connectome term alone adds almost nothing over persistence (NDM +0.11%) while FKPP adds +3.53%. The forecast may rest on local growth rather than spread along the connectome. The k = 0 ablation is planned to check this.
- The transfer run reports two NDM arms (the AD k with a = 0, zero-shot and with its own PD speed) and the paired difference clock_only minus ndm_clock. They describe what the growth term adds; they are not part of the verdict.
- Optimizer precision at these effect sizes (Adam, learning rate 0.01, linear k and a) has not been checked yet.
- Clipping burden at 0 makes zero regions free points for persistence and biases the fitted speed; a clipped-noise test already reports the bias.

## What "transfer" means

- The Nov 4 success rule, now called the gate, compares a frozen AD spreading shape plus one PD speed against persistence. A synthetic disease that follows a different rule (k 0.50, a 1.00 against AD k 0.80, a 0.70, an a/k difference of x2.29) also passes it. Passing the gate shows the frozen model forecasts PD at all, not that the two diseases share a rule.
- A shared-rule criterion sits on top of the gate (amendment of Nov 23). It compares the frozen AD shape with PD's own refit of k and a on PD test, through G = I_refit - I_clock or E = I_clock / I_refit; a calibration study chooses which one decides, its margin and the floor below which E is not computed.
- "Shared rule supported" means only this: no shape difference as large as a/k x2.29 was found, at the error rate the calibration measured. It does not mean the biology is identical. The calibration report also states the smallest a/k difference the test detects 80% of the time; smaller differences can go unseen.
- The calibration simulates cohorts that follow FKPP exactly, with assumed counts, gaps, noise and speeds. Real data follow neither rule exactly, and a PD refit can win by absorbing a misfit both diseases share. Its error rates hold for the simulated world, not as guarantees on real data.
- At PPMI size the criterion may not separate the rules at all. The calibration then says so before any PD test result exists, and the honest outcome is "inconclusive (interval)" at best.
- The placeholder calibration's margin level (c = 1.0, gain over persistence about 62-77%) is far stronger than the real AD in-domain gain (3.5%). At the two weak levels (true gain about 2% and 6%) almost every simulated cohort stopped at the gate, so the margin was barely tested there. The final calibration chooses the margin at the level matched to the PD-train descriptors.
- The signal size test assumes PD and healthy controls share the same measurement noise in w units; a scanner or site difference between the groups would move the ratio. Its threshold r comes from simulated cohorts whose control block is set from the train-only control descriptors.
- Healthy-control noise (`--train-checks`) is estimated from controls who also define the w-score reference, so it is in-sample and may slightly understate the noise.
- The margin set from placeholder parameters is provisional. The registered margin comes from a final calibration on train-only descriptors after the code freeze.
- The bootstrap confidence interval resamples PD test patients only, with k, a and c held fixed. It is conditional on the fits and on one seed-42 split.
- The per-patient speed arm restarts its forecast from the second scan and is compared with that scan carried forward. The primary arm still starts from the first scan.

## Data

- The cohorts are on different scales: OASIS-3 is a plain z-score; ADNI is adjusted for age at scan, sex and field strength; PPMI is adjusted for age at scan and sex with no scanner term. Both ADNI and PPMI therefore remove healthy aging from each trajectory the same way. The age slope is estimated across controls of different ages (cross-sectional), so it only approximates the aging rate within a person.
- No harmonisation between cohorts. No intracranial volume correction unless `--icv` is used, and `--icv` currently adjusts every region.
- PPMI has no scan dates. Time is age at visit minus the earliest retained scan age, and visit order is reconstructed from the data. The precision of age at visit is checked with `prep_ppmi.py --check-age-precision`.
- There is no stage or duration filter on PPMI unless `--pd-max-years` is used with `--mode transfer`.
- The distance-only null and the spin test are not built (no region centroids or surface coordinates in config).
- The stage-matched ADNI cohort (884 patients) is a different cohort from the full one (544), not a subset: it adds MCI patients and keeps only early AD scans. Cross-cohort differences in held-out persistence error are not controlled comparisons.
- The final calibration simulates AD cohorts with the PPMI healthy-control noise estimate, because no train-only ADNI noise estimate exists (`prep_adni.py` does not export cognitively normal trajectories). This assumes ADNI and PPMI measurement noise are similar (addendum item 18).

## Status

PPMI loading (`prep_ppmi.py`) has never been run on real PPMI files and the transfer analysis has not been run on real PD data.
