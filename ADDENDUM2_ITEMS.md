# Addendum 2: items to include

Running list of changes made before the rule file is locked. Arush writes the dated addendum from this; each item gets its date when it is committed.

1. PD split fractions are now a registered setting in the rule file (`split_fractions`). Defaults equal the old hard-coded 70/15/15. Commit 93fd21d, 2026-11-22.
2. The per-patient ridge grid is extended to 10 and 100, and the run warns when the chosen value sits at either end of the grid. Commit 93fd21d, 2026-11-22.
3. PPMI w-scores use age at scan plus sex, matching ADNI's `compute_wscores_adjusted` (commit 8b57e2e). ADNI is unchanged, so the verified AD results stay valid. Reason: both cohorts must remove healthy aging the same way, otherwise FKPP can beat persistence on PD by predicting normal aging. Limitation: the age slope is cross-sectional. The healthy-control run of the same transfer test (W6e) stays in the plan and should show no transfer after this fix.
4. Per-patient clock baseline change (commit 33ae974): the forecast restarts from the last observed scan (scan 2) and is scored against that scan carried forward. `clock_only` is also reported on the same subset starting from scan 2. The primary `clock_only` arm, from scan 1, is unchanged.
5. The clinical spec is removed from the primary registration. Commit 93fd21d, 2026-11-22.
6. Healthy-control trajectories are exported (`prep_ppmi.py --export-controls`, raw w-score units, before the clip) for the measurement-noise estimate in the signal check (commit 8b57e2e).
7. The rule file always records `pd_max_years` (null when unset) and the prep manifests of the AD and PD files (covariates, icv flag, input and output SHA-256). Registration is refused if a manifest is missing or was built with `--icv` (commit 1b43d55).
8. PPMI prep prints counts only: PD patients with 3+ scans, control subjects with 2+ scans, share of region-timepoints at x = 0 and share of consecutive-scan region pairs at x = 0 in both scans (commit 9ba2b56).
