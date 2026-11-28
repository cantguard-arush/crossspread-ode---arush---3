# Real-data run sheet

You run every command here; Claude reads no real file. Pipe each output through `check_paste.py` and paste only what it lets through. Steps marked "not built yet" are planned in the program plan and do not exist in the code.

Folders: `<repo>` is this repository. `<real>` is the folder whose child is `data\real`. Keep every real output outside `<repo>`.

## 0. Before any real run

1. Pull the latest `work-day1` commits into `<repo>` and copy the code into `<real>\code` (or run from there).
2. In the synthetic workspace: `python test_transfer.py` and `python seed_scan.py --self-test`.

## 1. ADNI check that the verified AD files are unchanged (run before step 2)

`prep_adni.py` now also writes a manifest next to each output. Re-running it rewrites the two AD CSVs, so confirm they come out identical.

```
mkdir "<backup folder>"
copy "<real>\data\real\Ad_atrophy_ADNI.csv" "<backup folder>\"
copy "<real>\data\real\Ad_atrophy_ADNI_early.csv" "<backup folder>\"
certutil -hashfile "<backup folder>\Ad_atrophy_ADNI.csv" SHA256
certutil -hashfile "<backup folder>\Ad_atrophy_ADNI_early.csv" SHA256
python prep_adni.py --stage-matched | python check_paste.py
certutil -hashfile "<real>\data\real\Ad_atrophy_ADNI.csv" SHA256
certutil -hashfile "<real>\data\real\Ad_atrophy_ADNI_early.csv" SHA256
```

- Identical hashes for both files: the verified AD results still hold. Continue.
- Any hash differs: stop. Paste only the row and patient counts of the backup and the new file for the file that changed. The in-domain AD numbers would then need re-running before anything else. Restore from the backup if needed.

## 2. PPMI column fill, healthy-control export and counts

```
python fill_ppmi_columns.py --data-dir "<PPMI export folder>" --out "<folder outside the repo>\prep_ppmi_filled.py"
python "<that folder>\prep_ppmi_filled.py" --check-age-precision --input-dir "<PPMI export folder>" | python check_paste.py
python "<that folder>\prep_ppmi_filled.py" --input-dir "<PPMI export folder>" --out-dir "<output folder outside the repo>" --export-controls | python check_paste.py
```

Paste back: the key to column-name mapping from the fill step (names only), the whole age-precision output, and from the prep run the funnel counts, the DIAGNOSTICS block (PD patients with 2+ and 3+ scans, control subjects with 2+ scans, control scans), and the two zero-share lines. The zero shares describe all PD patients in the output file before any split. They are an input description, not an outcome. The PD-train-only version comes from the train-only check (not built yet).

## 3. AD in-domain runs

```
python pipeline.py --data-source adni-early | python check_paste.py
python pipeline.py --data-source adni | python check_paste.py
```

Paste the lines with `loaded`, `[SPLIT]`, `Fitted k`, `Test Huber`, `MARGIN GATE` and `ATROPHY RANGES`.

## 4. AD seed scan

```
python seed_scan.py --cohort adni-early --pattern first --n-rewire 99 | python check_paste.py
```

## 5. Train-only descriptors for the final calibration

Needs `Pd_atrophy_PPMI.csv` and, for the noise estimate, `Hc_atrophy_PPMI.csv` in `<real>\data\real` (step 2's `--out-dir`). Run once per AD cohort you are considering:

```
python pipeline.py --mode transfer --ad-source adni-early --pd-source ppmi --train-checks | python check_paste.py
```

It fits no model and touches no PD test patient. PD descriptors come from the first 40% of the registered permutation, which is training data under both candidate splits; AD descriptors come from its train split; bins under 10 are merged. Paste back the whole `[TRAIN CHECKS]` block and the `[TRAIN CHECKS JSON]` line.

## 6. Not built yet, or not to be run yet

- Final calibration on the pasted descriptors (Claude builds the params file, including the simulated-control block for the signal ratio r from `hc_all` and `hc_noise`; you run `calibrate.py`).
- Rule file (`--write-prereg --prereg-path prereg/prereg.json`), commit, push, `git fetch`. Not to be written until the remaining addendum-2 items are done and the addendum is dated. A real evaluation run refuses unless the rule file is committed, pushed and unchanged, and the analysis code has no uncommitted changes.
- The transfer run itself.
- The negative control: the same run with `--pd-source ppmi-hc` (PPMI healthy controls with 2+ scans, from step 2's `--export-controls`), with its own rule file (for example `prereg/prereg_hc.json`). Expected: no transfer.
