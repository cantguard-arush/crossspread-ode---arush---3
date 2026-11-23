# CrossSpreadODE

Code only. No data is included.

## Setup

    pip install torch torchdiffeq scipy pandas numpy

## Folder layout

Keep the code folder next to `config` and `data`. The scripts find them one level up.

    config/ground_truth_params.json
    data/synthetic/        fake data used by the tests
    data/real/             real data (never commit)
    code/                  all the .py files

## Run

Sanity checks (fake data, safe to run anywhere):

    python seed_scan.py --self-test
    python test_transfer.py

Seed scan on real ADNI data (run on your own computer):

    python seed_scan.py --cohort adni-early --pattern first --out seed_adni.csv

Fit on a real cohort:

    python pipeline.py --data-source adni-early

AD to PD transfer test (needs a saved pass rule first, the code refuses without it):

    python pipeline.py --mode transfer --ad-source adni --pd-source ppmi

Optional flags: `--icv`, `--pd-max-years N`

## Files

| File | Use |
|---|---|
| pipeline.py | fits the models, runs all modes |
| transfer.py | the AD to PD transfer test |
| seed_scan.py | seed sanity check |
| prep_oasis.py, prep_adni.py, prep_ppmi.py | turn raw tables into atrophy scores |
| build_connectome_82region.py | builds the connectome |
| fill_ppmi_columns.py | fills PPMI column names, always pass --data-dir |
| test_transfer.py | tests on synthetic data |
