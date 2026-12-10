# Status

Updated every session. Synthetic work only unless a line says otherwise; real-data steps are run by Shaunak from `RUN_SHEET.md`.

## 2026-12-09

**Where the code is.** Local branch `work-day1`. GitHub `main` (CrossSpreadODENew) is at `b178ce2` (pushed after the full suite passed 23 of 23 on `405eda4`). `bdb3116` (check_paste formats for prep_adni.py) and this docs commit are pushed only after the full suite passes on `bdb3116`. No tag yet: the code-freeze tag waits for Arush to confirm the tie-break.

**Done this session**
- Addendum item 16 (`28f2ef2`, pushed): which controls count toward the threshold of 30 (those with a consecutive-scan interval no longer than the PD-train median), and the direction-only fallback. Pushed before any PPMI control count was seen.
- `check_paste.py` is now an allowlist (`dd85010`): only the approved aggregate formats of run-sheet steps 1, 2a, 2b and 5 pass; counts under 10 print as <10; paths as [path]; a traceback as its last line, message withheld if it holds a number. Fake-line tests and a check that the prep paste-back lines pass.
- Rule-file wording of the E floor (`a1ef6d6`): "or, with E as the statistic, E is withheld because I_refit or its CI lower bound is at or below the E floor"; the rule that sets the floor is recorded next to its value.
- Calibration tie-break (`405eda4`, tentative until Arush confirms): power, then x1.5 detection, then x2.29 detection, then G over E, then the smaller margin; the order of the names no longer decides. The placeholder report's choice is unchanged (G at 0.02).
- Healthy-control run expectation (addendum items 3 and 14, run sheet): inconclusive (signal); if the signal check passes, no transfer.
- Run sheet: real-run workspace `C:\Users\udaym\Downloads\CrossSpreadODE` with `SCRIPTS`; folder check; step 2 split into 2a and 2b; email of the rule-file hash and commit ID before the PD run.
- Full suite on `a1ef6d6`: 21 of 21 finished tests passed; stopped before the last test because the tie-break commit needed a new run.
- Full suite on `405eda4`: 23 of 23 passed (about 50 min). Every reference number is unchanged from the `a1ef6d6` run (fixture verdict, same-rule G +0.0003, c recovery, c identity max diff 3.5e-18, nulls, AD wiring +73.68%; default run identical).
- Addendum: item 9 states how the E floor is set and that the rule file records `e_floor_rule`; item 10 gives the tie-break history (76% vs 32% are set A, 78% vs 36% set B); item 17 reserved for the PD split rule (draft with Arush, not committed); item 18 and LIMITATIONS state the assumption that ADNI noise equals the PPMI control noise. No ADNI control-noise option built.
- `check_paste.py` formats for every count, funnel and status line of `prep_adni.py`, with one fake line per approved format of `prep_adni.py`, `fill_ppmi_columns.py` and `--check-age-precision` in its self-test (80 cases) (`bdb3116`).
- Timing found: `fill_ppmi_columns.py` shows cohort category row counts on screen and `--check-age-precision` prints pooled visit-gap statistics, so both wait until items 16 and 17 are dated.

**Next**
- Shaunak: copy `bdb3116`, the fake-line check of `check_paste.py`, then step 1. Step 2a and 2b after Arush dates items 16 and 17; step 5 from the tagged code.
- Arush: confirm the tie-break (final statistic is his call), date addendum 2 (items 1-16), tell Dr. Raj before the rule file.
- Claude: final calibration parameters from the step 5 descriptors.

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
