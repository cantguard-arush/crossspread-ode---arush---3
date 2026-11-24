# Status

Updated every session. Synthetic work only unless a line says otherwise; real-data steps are run by Shaunak from `RUN_SHEET.md`.

## 2026-11-23

**Where the code is.** Local branch `work-day1`. GitHub `main` (CrossSpreadODENew) is at `93fd21d` (day 1). Everything after it is local and not pushed. Nothing is pushed until Shaunak says so, and only after the full suite passes.

**Done this session**
- Full suite on `365d170`: 13 of 14 passed. `test_default_run_identical` differed from the baseline only in 12 neural-correction conservation sums (about 1e-18, exactly 0 in exact arithmetic; every `max|corr_i|` and every other line identical). Approved fix: sums below 1e-12 compare as 0, every other character must match, and every differing line is printed.
- Shared-rule criterion (amendment of Nov 23, addendum-2 item 9):
  - G and E on PD test from the same resamples as every arm (`e8a1ae6`).
  - Verdict categories in order: signal, gate (none / partial / transfer), shared-rule interval; `--calibration` option, off by default (`dbd5ac7`).
  - `calibrate.py` and placeholder `calibration_params.json` (`30897ba`). The margin is chosen at the strong level only; the two weak levels (true gain about 2% and 6%) are a false-positive check with the chosen margin, set B only (`2216811`). The 2% gate is unchanged.
  - Registration: the rule file records the gate rule, verdicts, shared-rule settings and calibration hashes. Real-data registration refuses without a final, non-stale calibration that chose a margin, and without a signal criterion.
- Confirmed: `patient_split` slices one seeded permutation, so the 40% train set of 40/20/40 is the first part of the 70% train set of 70/15/15.

**Running / next**
- Placeholder calibration: Stage 0 timing first, then the full grid (one heavy job at a time).
- Controls against the provisional report: the different-rule fixture must return "useful but rule differs", a planted same-rule cohort "shared rule supported".
- Then, if time allows: train-only descriptors (`--train-checks`), healthy-control signal criterion with the inconclusive path, NDM transfer condition, tracked rule-file location, gate coverage of constants, manifests and code hashes.

**Waiting on Shaunak / Arush**
- Real PPMI counts and train-only descriptors for the final calibration.
- Arush: date addendum 2 and tell Dr. Raj about the amendment before the rule file is written.
- Rule file: not written; not until the remaining addendum-2 items are done and the addendum is dated.
