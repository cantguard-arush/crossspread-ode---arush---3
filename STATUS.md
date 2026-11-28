# Status

Updated every session. Synthetic work only unless a line says otherwise; real-data steps are run by Shaunak from `RUN_SHEET.md`.

## 2026-11-27

**Where the code is.** Local branch `work-day1`. GitHub `main` (CrossSpreadODENew) was at `a03dd58` at the start of this session; everything after it is pushed only after the full suite passes.

**Done this session**
- Placeholder calibration (synthetic only; 1,700 PD cohorts, about 5.3 h in all). The first pick, E at 0.95, won a four-way tie only by the order of the names. Ties now go to detection of the mild a/k x1.5 difference on new set-A cohorts (`9f7056e`); finished cohorts were reused after one recomputed identically. Provisional choice: **G at margin 0.02**, E floor 0.0195. Set B: power 100% (200/200), false-shared 0% (0/200, Wilson upper 1.9%). Detection: x1.25 6%, x1.5 78%, x1.75 99%, x2.29 100%. Weak levels: false-positive check passed, but almost every cohort stopped at the gate there.
- Both controls against that report (`test_transfer.py`): the different-rule fixture returns "useful but rule differs" (G +0.0933 [+0.0570, +0.1197]); a planted same-rule cohort returns "shared rule supported" (G +0.0003 [-0.0006, +0.0014]). Each asserts only when the calibration gives that verdict at least 99% of the time in the matching cell.
- `--train-checks` (`93a66b8`): train-only descriptors and healthy-control noise for the final calibration.
- NDM arms and the growth-term readout (`3037c1a`). On the fixture, ndm_clock gains +1.38% and the growth term +68.91 points.
- Full suite on `4af4332`: 20 of 20 passed; pushed to GitHub `main`.
- PPMI healthy-control source `--pd-source ppmi-hc` for the negative-control run, with its own manifest and rule file.
- Full suite on `2765e20`: 21 of 21 passed; pushed to GitHub `main`.
- Signal criterion (`9ec5296`, addendum item 15), approved rule: size and direction, direction only with fewer than 30 controls. On Shaunak's correction the size test uses the unclipped scale u = -w/3 for PD and controls (on fake data with controls near zero, the clipped test let a no-progression PD cohort pass 100% of the time; the unclipped one 5.0%). Placeholder r = 1.015 (clipped would be 1.092); no-progression cohorts pass both tests 0/100. At the weak levels most cohorts are now "inconclusive (signal)" (94/100 at a 2% true gain, about 80/100 at 6%). Margin choice unchanged: G at 0.02.
- Gate coverage and tracked rule file (`1431d0b`): constants, library versions, code and input hashes in the rule file; real evaluation needs `prereg/prereg.json` committed, pushed and unchanged.

**Next**
- Code freeze, then the real steps in `RUN_SHEET.md` (counts, train checks), then the final calibration on those descriptors, then both controls re-run with the final margin.

**Waiting on Shaunak / Arush**
- Real PPMI counts and train-only descriptors.
- Arush: date addendum 2 (items 1-15) and tell Dr. Raj about the amendment before the rule file is written.
- Q4 (independent timestamp, repo privacy), Q5 (real-run workspace location).
- Rule file: not written.

## 2026-11-23

- Full suite on `365d170`: 13 of 14 passed; the default-run test differed only in 12 rounding-level conservation sums. Approved fix: sums below 1e-12 compare as 0 (`fe95d7f`).
- Shared-rule criterion (addendum-2 item 9): G and E (`e8a1ae6`), verdicts and `--calibration` (`dbd5ac7`), `calibrate.py` (`30897ba`), registration (`db4535a`), docs (`a03dd58`). Full suite on `a03dd58`: 17 of 17 passed; pushed to GitHub `main`.
- Margin chosen at the strong level only, weak levels as a false-positive check (`2216811`); grid trimmed to about 6 h (`499928b`).
- Confirmed: `patient_split` slices one seeded permutation, so the 40% train set of 40/20/40 is the first part of the 70% train set of 70/15/15.
