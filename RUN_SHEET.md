# Real-data run sheet

You run every command here; Claude reads no real file. Pipe each output through `check_paste.py` and paste only what it lets through. `check_paste.py` is an allowlist: a line passes only if it matches an approved aggregate format of steps 1, 2a, 2b or 5; every other line prints as `[line withheld]`, counts under 10 print as `<10`, paths as `[path]`, and a Python error as its last line only (message withheld if it holds a number). Steps marked "not built yet" are planned in the program plan and do not exist in the code.

Folders: `<repo>` is this repository (`C:\Users\udaym\ode-test\upload`). The real-run workspace is `C:\Users\udaym\Downloads\CrossSpreadODE` (`$WS` below), and the scripts run from `$WS\SCRIPTS`, because every script looks for its data in the parent of its own folder:

- `$WS\config\ground_truth_params.json` (region order): read by `pipeline.py`, and through it by `transfer.py`, `calibrate.py` and `seed_scan.py`; also `prep_oasis.py` and `build_connectome_82region.py`.
- `$WS\SYNTHETIC DATA\ground_truth_params.json` (region order): read by `prep_adni.py` only.
- `$WS\ADNI DATA`: the raw ADNI tables, read by `prep_adni.py` only.
- `$WS\data\real`: the prepared cohort files and `connectome_82region.csv`, written by the prep scripts and read by `pipeline.py`.
- The PPMI export folder is passed by `--input-dir` / `--data-dir`, so `prep_ppmi.py` and `fill_ppmi_columns.py` read neither `config` nor `SYNTHETIC DATA`.

Keep every real output outside `<repo>`.

Every command below is typed in your own PowerShell window, one at a time. Python output goes through `cmd /c "... 2>&1 | python check_paste.py"` so error messages are checked too, and so PowerShell does not alter the text.

## 0. Before any real run

1. In the synthetic workspace: `python test_transfer.py` and `python seed_scan.py --self-test`.
2. Set up the window, copy the frozen code (tag `code-freeze`) into the workspace and check the folders. The folder check prints only OK or MISSING per folder; paste those five lines back directly.

```
$env:PYTHONIOENCODING = "utf-8"
$env:WS = "C:\Users\udaym\Downloads\CrossSpreadODE"
$WS = $env:WS
git -C C:\Users\udaym\ode-test\upload archive --format=zip -o "$env:TEMP\code-freeze.zip" code-freeze
Expand-Archive "$env:TEMP\code-freeze.zip" -DestinationPath "$WS\SCRIPTS" -Force
foreach ($d in "SCRIPTS", "config", "SYNTHETIC DATA", "ADNI DATA", "data\real") { if (Test-Path "$WS\$d") { "$d OK" } else { "$d MISSING" } }
cd "$WS\SCRIPTS"
```

## 1. ADNI check that the verified AD files are unchanged (run before step 2)

`prep_adni.py` now also writes a manifest next to each output. Re-running it rewrites the two AD CSVs, so confirm they come out identical.

```
$BK = "$WS\backup_ad"
New-Item -ItemType Directory -Force $BK
Copy-Item "$WS\data\real\Ad_atrophy_ADNI.csv", "$WS\data\real\Ad_atrophy_ADNI_early.csv" $BK
cmd /c "python prep_adni.py --stage-matched 2>&1 | python check_paste.py"
foreach ($f in "Ad_atrophy_ADNI.csv", "Ad_atrophy_ADNI_early.csv") { if ((Get-FileHash "$BK\$f").Hash -eq (Get-FileHash "$WS\data\real\$f").Hash) { "$f MATCH" } else { "$f DIFFERENT" } }
```

Paste back only the two MATCH or DIFFERENT lines.

- Both MATCH: the verified AD results still hold. Continue.
- Any hash differs: stop. Paste only the row and patient counts of the backup and the new file for the file that changed. The in-domain AD numbers would then need re-running before anything else. Restore from the backup if needed.

## 2. PPMI column fill, healthy-control export and counts

Set `$env:PPMI` to your PPMI export folder first.

**2a (only after addendum items 16 and 17 are dated and pushed: the fill script shows cohort category row counts on screen, and the age-precision check prints pooled visit-gap statistics).** The fill script asks you which cohort value means healthy control, so it runs without the filter; its category list with row counts stays on your screen only. Afterwards select the `column matches (names only):` block and the last three lines in the window, copy them, and run the `Get-Clipboard` line.

```
$env:PPMI = "<PPMI export folder>"
python fill_ppmi_columns.py --data-dir "$env:PPMI" --out "$WS\SCRIPTS\prep_ppmi_filled.py"
Get-Clipboard | python check_paste.py
cmd /c 'python prep_ppmi_filled.py --check-age-precision --input-dir "%PPMI%" 2>&1 | python check_paste.py'
```

**2b (only after addendum item 16 is pushed and Arush has dated the addendum; prints the healthy-control count).**

```
cmd /c 'python prep_ppmi_filled.py --input-dir "%PPMI%" --out-dir "%WS%\data\real" --export-controls 2>&1 | python check_paste.py'
```

Paste back: from 2a, the filtered column matches and the whole filtered age-precision output; from 2b, the funnel counts, the DIAGNOSTICS block (PD patients with 2+ and 3+ scans, control subjects with 2+ scans, control scans), the two zero-share lines and the `[HC EXPORT]` count line, as `check_paste.py` prints them. The zero shares describe all PD patients in the output file before any split. They are an input description, not an outcome. The PD-train-only version comes from step 5.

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

Needs `Pd_atrophy_PPMI.csv` and, for the noise estimate, `Hc_atrophy_PPMI.csv` in `$WS\data\real` (step 2's `--out-dir`). Run once per AD cohort you are considering:

```
cmd /c "python pipeline.py --mode transfer --ad-source adni-early --pd-source ppmi --train-checks 2>&1 | python check_paste.py"
cmd /c "python pipeline.py --mode transfer --ad-source adni --pd-source ppmi --train-checks 2>&1 | python check_paste.py"
```

It fits no model and touches no PD test patient. PD descriptors come from the first 40% of the registered permutation, which is training data under both candidate splits; AD descriptors come from its train split; bins under 10 are merged. Paste back the whole `[TRAIN CHECKS]` block and the `[TRAIN CHECKS JSON]` line.

## 6. Not built yet, or not to be run yet

- Final calibration on the pasted descriptors (Claude builds the params file, including the simulated-control block for the signal ratio r from `hc_all` and `hc_noise`; you run `calibrate.py`).
- Rule file (`--write-prereg --prereg-path prereg/prereg.json`), commit, push, `git fetch`. Not to be written until the remaining addendum-2 items are done and the addendum is dated. A real evaluation run refuses unless the rule file is committed, pushed and unchanged, and the analysis code has no uncommitted changes.
- **Right after the push and before the PD run:** email the rule file's SHA-256 and the commit ID to Dr. Raj and one teacher. In `<repo>`: `python -c "import hashlib; print(hashlib.sha256(open('prereg/prereg.json','rb').read().replace(b'\r\n', b'\n')).hexdigest())"` (line endings normalised, so the hash matches the file on GitHub) and `git rev-parse HEAD`. Do not start the PD run until that email is sent.
- The transfer run itself.
- The negative control: the same run with `--pd-source ppmi-hc` (PPMI healthy controls with 2+ scans, from step 2's `--export-controls`), with its own rule file (for example `prereg/prereg_hc.json`). Expected: inconclusive (signal); if the signal check passes, no transfer.
