# AI use log

Parts of this code were written with Claude and Claude Code. Each entry lists the date, the tool and what it did. Shaunak reviews and explains every change.

Entries before 2026-11-22 were not dated in the session that wrote this file; Shaunak adds them from his own records.

| Date | Tool | What it did |
|---|---|---|
| not recorded | Claude Code (Sonnet 5.5) | Replaced the stale not-run notes in `pipeline.py`; added `seed_scan.py` with a synthetic self-test; rebuilt the synthetic baseline for `test_transfer.py` from the pre-speed-fix pipeline and edited the test to use live values; ran synthetic tests only |
| not recorded | Claude Code (Sonnet 5.5) | Added optional `--icv`, `--pd-max-years` and `--check-age-precision` (all off by default); added a Limitations section; ran the synthetic tests |
| not recorded | Claude Code (Sonnet 5.5) | Read-only code audit of the repository |
| 2026-11-22 | Claude Code (Sonnet 5.5) | Rebased the code onto the GitHub `main`, added `.gitattributes`, pushed to `CrossSpreadODENew` |
| 2026-11-22 | Claude Code (Sonnet 5.5) | Wrote the program plan to ISEF 2027 after reading the code (no data opened, nothing run) |
| 2026-11-22 | Claude Code (Sonnet 5.5) | Day-1 tasks T0.2, T0.4, T0.5, T2.2, T2.4, T3.10: paste scrubber `check_paste.py`; `LIMITATIONS.md` and this log; corrected stale adni-early text in `pipeline.py` and `prep_adni.py`; `fill_ppmi_columns.py` no longer searches the home folder and needs `--data-dir` and `--out`; split fractions now a registered setting; clinical spec removed from the rule file; per-patient ridge grid extended to 10 and 100 with an edge warning; two new synthetic tests |
| 2026-11-22 | Claude Code (Sonnet 5.5) | T3.1 PPMI w-scores use age at scan plus sex and optional control export; T3.2 per-patient clock restarts from the last observed scan; T2.6 count printouts; T2.5 prep manifests recorded in the rule file; generated `synthetic_baseline.txt` from the pushed main code. Synthetic data only, no real file read |
