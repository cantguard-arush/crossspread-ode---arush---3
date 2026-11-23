"""Convert raw ADNI FreeSurfer 7.x measurements into the model-ready CSV that
pipeline.py consumes, as a SEPARATE cohort from the OASIS-3 output.

This is the ADNI sibling of prep_oasis.py. It mirrors that script's structure --
map 82 regions, label scans by diagnosis, w-score against controls, save raw
w-scores -- but differs from it in three ways that matter:

1. The w-score IS covariate-adjusted. prep_oasis.compute_wscores computes a plain
   z-score against the control mean and SD, a disclosed limitation, because OASIS's
   export carried no usable age/sex covariates. ADNI ships PHC_Age_Diagnosis and
   PHC_Sex per visit, so compute_wscores_adjusted below regresses out age and sex
   before scoring, plus scanner field strength (see FIELD_STRENGTH_COL). The two
   functions are deliberately NOT the same name: a plain z-score and an adjusted
   w-score are different quantities and must not be silently interchanged.

2. Scans are joined to diagnoses on real calendar dates. Both ADNI files carry a
   true EXAMDATE, so the merge is date-to-date rather than OASIS-3's
   days-since-entry proximity join.

3. The cohort is restricted to FSVER 7.2.0. See FSVER_KEEP below -- this is the
   single most consequential filter in the script and the reasoning is recorded
   there rather than buried in main().

Output is data/real/Ad_atrophy_ADNI.csv, holding RAW (unflipped, unscaled)
w-scores in the same column layout as OASIS-3's Ad_atrophy_real.csv:
patient_id, time_years, then the 82 regions in REGION_ORDER. pipeline.py applies
atrophy_score_normalize on load (pipeline.py line ~625), so the burden transform
must be applied exactly once, downstream. Saving pre-transformed values here would
make pipeline.py apply it a second time and silently corrupt the burden scale;
Step 5 therefore applies the transform as a REPORTED PREVIEW only.

ADNI and OASIS-3 are NOT merged. Different scanners, sites and acquisition
protocols, with no cross-cohort harmonisation performed -- that is separate,
unstarted work. This script never reads or writes Ad_atrophy_real.csv.

    python prep_adni.py                    (writes Ad_atrophy_ADNI.csv)
    python prep_adni.py --stage-matched    (that, plus Ad_atrophy_ADNI_early.csv)

--stage-matched additionally writes a SECOND, separate cohort restricted to the
disease stage PPMI actually enrols: MCI scans plus AD scans within
STAGE_WINDOW_YEARS of first diagnosis, with the MCI-only patients further required
to be amyloid-PET-positive near their first in-cohort scan. It never modifies
Ad_atrophy_ADNI.csv. See build_stage_matched_cohort and amyloid_confirm_mci_only
for why that cohort is needed and why the amyloid requirement is asymmetric.

Requires "ADNI DATA/UCSFFSX7_09Aug2026.csv",
"ADNI DATA/ADSP_PHC_DEMODX_09Aug2026.csv", "ADNI DATA/DATADIC_09Aug2026.csv"
and "SYNTHETIC DATA/ground_truth_params.json". --stage-matched additionally
requires "ADNI DATA/UCBERKELEY_AMY_6MM_22Aug2026.csv"; the default run does not
read it.

Runs entirely locally under the ADNI Data Use Agreement. Every print in this file
is a column name, a count, or an aggregate statistic. No raw row, subject ID or
individual patient value is ever printed. Patient-level values are written only
to the output CSV inside this project folder.
"""

import argparse
import json
import re
import numpy as np
import pandas as pd
from pathlib import Path

# REGION_ORDER, Z_CAP and the burden transform are imported, never redefined. One
# definition of each governs the whole project; a local copy could drift from
# prep_oasis.py's and from ground_truth_params.json.
from prep_oasis import (
    REGION_ORDER,
    SUBCORTICAL,
    Z_CAP,
    atrophy_score_normalize,
    report_atrophy_score_transform,
    write_manifest,
)

BASE_DIR = Path(__file__).resolve().parent.parent
ADNI_DIR = BASE_DIR / "ADNI DATA"
CONFIG_DIR = BASE_DIR / "SYNTHETIC DATA"
REAL_DATA_DIR = BASE_DIR / "data" / "real"

FSX_CSV = ADNI_DIR / "UCSFFSX7_09Aug2026.csv"
DEMO_CSV = ADNI_DIR / "ADSP_PHC_DEMODX_09Aug2026.csv"
DATADIC_CSV = ADNI_DIR / "DATADIC_09Aug2026.csv"

# Amyloid PET. Read ONLY under --stage-matched; the default 544-patient build never
# opens it. UCBERKELEY_AMY_6MM ships a precomputed binary AMYLOID_STATUS (a threshold
# on the cortical summary SUVR normalised by whole cerebellum) that is harmonised
# across the three tracers present here (FBP, FBB, NAV). Use that column, never a raw
# SUVR: the dictionary warns explicitly that SUVRs from different tracers are not
# comparable, which would be the same class of batch effect as FSVER and field
# strength, and this cohort spans all three tracers.
AMY_CSV = ADNI_DIR / "UCBERKELEY_AMY_6MM_22Aug2026.csv"
AMY_SUBJECT_COL = "RID"
AMY_DATE_COL = "SCANDATE"
AMY_STATUS_COL = "AMYLOID_STATUS"

OUT_CSV = REAL_DATA_DIR / "Ad_atrophy_ADNI.csv"

# Stage-matched cohort, written ONLY under --stage-matched. A separate file: the
# 544-patient Ad_atrophy_ADNI.csv above is verified and is never read or rewritten
# by this path.
OUT_CSV_EARLY = REAL_DATA_DIR / "Ad_atrophy_ADNI_early.csv"

# Window, in years after a patient's FIRST confirmed AD diagnosis, within which an
# AD-labelled scan still counts as early-stage. Mirrors PPMI's "within 2 years of
# diagnosis" de novo enrolment criterion, so an AD-trained model is fitted on the
# same slice of the disease course it will later be asked to transfer onto.
#
# 2.0 IS A PROPOSAL PENDING SIGN-OFF, not a tuned value. It was chosen against the
# measured distribution of years-since-first-AD-diagnosis in the existing cohort
# (median 0.58, 75th pct 1.15, max 11.09) on two grounds:
#
#   - It is PPMI's actual criterion, so the match is to a real enrolment rule
#     rather than to a number that happens to suit this data.
#   - The cohort saturates there. Usable (2+ timepoint) patients by window:
#     1yr->1321, 2yr->1367, 3yr->1372, 4yr->1374, 5yr->1374. Past 2 years the
#     window buys ~7 more patients while readmitting exactly the long-diagnosed
#     tail (out to 11 years) that this cohort exists to exclude.
#
# Like Z_CAP this is fixed BEFORE any transfer result exists and must not be
# retuned afterwards; moving it to flatter a transfer number would make the
# stage-match a free parameter.
STAGE_WINDOW_YEARS = 2.0

# How close an amyloid PET scan must sit to a patient's first in-cohort scan to be
# read as that patient's amyloid status during the modelled window. Applies to
# MCI-only patients; see amyloid_confirm_mci_only for why only those.
#
# 365 days, SIGNED OFF, chosen against measured coverage rather than convenience.
# Of the 560 MCI-only patients holding any amyloid PET at all, a +/-365d window
# captures 493 (88.0%). Widening buys almost nothing and costs the claim: +/-730d
# reaches 499 (+6 patients) and +/-1095d reaches 503 (+10), while a status read three
# years off the scan being modelled is no longer evidence about that scan. Positivity
# is flat across all three windows (44.8% / 45.3% / 45.1%), so the window is not
# selecting a convenient rate either.
#
# Like Z_CAP and STAGE_WINDOW_YEARS this is fixed BEFORE any transfer result exists
# and must not be retuned afterwards.
AMYLOID_MATCH_DAYS = 365

SUBJECT_COL = "RID"
DATE_COL = "EXAMDATE"

# Diagnosis coding. ADSP-PHC ships PHC_Diagnosis as an unlabelled numeric code and
# DATADIC carries no entry for the PHC_* fields, so the ordering was established
# from the data itself rather than assumed: PHC_Latest_Diagnosis >= PHC_Diagnosis
# in 97.3% of rows, within-subject transitions increase vs decrease 3.64:1, mean
# age rises across 1/2/3 (74.2 / 74.7 / 76.5) and mean education falls
# (16.5 / 16.0 / 15.5). That is an ordinal severity scale, higher = worse.
# Code 4 (47 rows, 0.3%) does not fit the gradient and is unidentified, so it is
# excluded from BOTH groups rather than guessed into one.
DIAGNOSIS_COL = "PHC_Diagnosis"
CONTROL_LABEL = 1        # cognitively normal -> control reference group
MCI_LABEL = 2            # excluded from the main cohort; INCLUDED in --stage-matched
AD_LABEL = 3             # dementia -> patient group
EXCLUDED_LABELS = [4]    # unidentified code, excluded from both groups

AGE_COL = "PHC_Age_Diagnosis"
SEX_COL = "PHC_Sex"

# FreeSurfer version restriction. The 7.x combined file was chosen for version
# consistency, but it does not have it: FSVER splits 7.2.0 (11084 rows) vs 7.4.1
# (1206 rows), and that split is PERFECTLY confounded with PHASE -- 7.4.1 is
# exactly ADNI4, 1:1 in both directions. Two consequences drove this restriction:
#
#   - A version covariate is not statistically identifiable. Perfect collinearity
#     with phase means a regression cannot separate a FreeSurfer-version effect
#     from a genuine ADNI4-cohort effect; adjusting for one adjusts away the other.
#   - 386 subjects have scans under both versions, so keeping both would inject an
#     artifactual step into individual trajectories -- precisely the longitudinal
#     signal this project's ODE is fitted to.
#
# Restricting to 7.2.0 keeps 90% of rows (ADNI1/GO/2/3, 2599 subjects) with 99.9%
# region completeness, versus 578/1206 complete rows under 7.4.1. The cost is that
# ADNI4 is dropped, and ADNI4 is where 100% of the QC columns are populated -- see
# report_qc_status().
FSVER_COL = "FSVER"
FSVER_KEEP = "7.2.0"

# Scanner field strength. ADNI1 ran mostly at 1.5T while ADNI2/3 ran at 3T, and the
# measurement offset between them is large: averaged over all cortical regions,
# mean thickness is 2.2517 mm at 1.5T vs 2.3823 mm at 3T, an offset on the order of
# a full control SD and therefore comparable in size to the disease effect being
# measured. 229 subjects have scans at both strengths, so leaving it alone would put
# an artifactual step mid-trajectory -- the same failure mode FSVER_KEEP guards
# against.
#
# It is handled differently from FSVER because it CAN be: field strength is not
# confounded with phase (both strengths appear within ADNI1, ADNI2 and ADNIGO), so
# the design matrix has rank to separate it and the offset can be regressed out
# instead of throwing away 4480 rows. It enters compute_wscores_adjusted as a third
# covariate, coded 3T = 1, 1.5T = 0.
FIELD_STRENGTH_COL = "FIELD_STRENGTH"
ADNI_ICV_COLUMN = None
FIELD_STRENGTH_CODES = {"1.5T": 0.0, "3T": 1.0}

# Same-visit duplicate resolution. 584 (subject, date) pairs carry more than one
# row: 230 are the same visit imaged at both 1.5T and 3T, and 354 are repeat
# processing at one strength. The solver cannot accept two states at one timepoint,
# so one row per visit is kept -- 3T first because it is the higher-resolution
# acquisition and the cohort majority, then lowest IMAGEUID purely so the choice is
# reproducible across runs rather than dependent on row order.
IMAGE_ID_COL = "IMAGEUID"

# Window for matching a scan to a clinical visit. ADNI's imaging and clinical
# visits are scheduled together, so most scans match within days; 365 mirrors
# prep_oasis.WINDOW_DAYS so the two cohorts are labelled on comparable rules.
WINDOW_DAYS = 365
WINDOW_DAYS_COMPARISON = [180, 365]

# OASIS-3's published retention, for the Step 7 comparison: of 264 AD patients with
# at least one labelled scan, 89 (33.7%) had 2 or more.
OASIS_AD_PATIENTS = 264
OASIS_AD_MULTIVISIT = 89

DATADIC_TABLE = "UCSFFSX7"

# Dictionary TEXT is formatted "<measure> (<stats file>) of <RegionName>", e.g.
# "Thickness Average (aparc.stats) of RightParacentral".
DATADIC_TEXT_PATTERN = re.compile(
    r"^(?P<measure>.+?)\s+\((?P<stats>[\w.]+)\)\s+of\s+(?P<region>.+?)\s*$"
)

# ADNI writes region names as CamelCase with no separators, and three of our
# canonical names have no rule-based spelling in that scheme. Everything else
# matches on a plain lowercase-alphanumeric comparison.
SUBCORTICAL_VARIANTS = {
    "thalamus": ["thalamusproper", "thalamus"],
    "caudate": ["caudate"],
    "putamen": ["putamen"],
    "pallidum": ["pallidum"],
    "hippocampus": ["hippocampus"],
    "amygdala": ["amygdala"],
    "accumbens": ["accumbensarea", "accumbens"],
}
CORTICAL_VARIANTS = {
    "bankssts": ["bankssts", "banksstsuperiortemporalsulcus"],
}

CORTICAL_SUFFIX = "TA"      # Thickness Average -- matches OASIS's cortical thickness
SUBCORTICAL_SUFFIX = "SV"   # Subcortical Volume -- matches OASIS's subcortical volume


def _norm(s):
    """Lowercase a name and strip every non-alphanumeric character.

    Collapses the spelling differences between our canonical names and ADNI's
    dictionary text -- "L_parsopercularis" vs "LeftParsOpercularis" vs
    "Left-Pars-Opercularis" all reduce to the same key.
    """
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def parse_datadic(datadic_df):
    """Extract the UCSFFSX7 ST-code definitions from the ADNI data dictionary.

    Returns a DataFrame of (fld, suffix, measure, region_text, rnorm). The
    dictionary covers a dozen FreeSurfer tables that reuse the same ST-codes for
    DIFFERENT regions, so it is filtered to TBLNAME == UCSFFSX7 first; matching
    against the unfiltered dictionary would silently map some regions using another
    table's numbering.
    """
    # --- Keep only this table's ST-code rows ---
    rows = datadic_df[
        (datadic_df["TBLNAME"].astype(str) == DATADIC_TABLE)
        & datadic_df["FLDNAME"].astype(str).str.fullmatch(r"ST\d+[A-Za-z]{2}")
    ]

    # --- Split each TEXT into its measure and its region name ---
    recs = []
    unparsed = []
    for _, r in rows.iterrows():
        m = DATADIC_TEXT_PATTERN.match(str(r["TEXT"]).strip())
        if not m:
            unparsed.append(str(r["FLDNAME"]))
            continue
        recs.append({
            "fld": str(r["FLDNAME"]),
            "suffix": str(r["FLDNAME"])[-2:].upper(),
            "measure": m.group("measure"),
            "region_text": m.group("region"),
            "rnorm": _norm(m.group("region")),
        })

    parsed = pd.DataFrame(recs)
    return parsed, len(rows), unparsed


def build_region_map(parsed, fsx_columns):
    """Map each of our 82 canonical region names to its ADNI ST-code column.

    Returns (col_map, unmapped). Cortical regions take the TA (Thickness Average)
    column and subcortical regions take the SV (Subcortical Volume) column, so the
    measurement type matches what prep_oasis.py used for the same region and the
    two cohorts stay comparable in kind.

    A region is only accepted on a UNIQUE match. An ambiguous match is reported as
    unmapped rather than resolved by taking the first hit, because picking the
    wrong ST-code would put a real measurement of the wrong brain region into the
    right column -- an error no downstream check would catch.
    """
    col_set = set(fsx_columns)
    col_map = {}
    unmapped = []

    for region in REGION_ORDER:
        hemi, base = region.split("_", 1)
        side = "left" if hemi == "L" else "right"

        # --- Choose the measurement type for this region class ---
        if base in SUBCORTICAL:
            want_suffix = SUBCORTICAL_SUFFIX
            variants = SUBCORTICAL_VARIANTS.get(base, [base])
        else:
            want_suffix = CORTICAL_SUFFIX
            variants = CORTICAL_VARIANTS.get(base, [base])

        # --- Look for a dictionary entry naming this side and region ---
        targets = [_norm(side + v) for v in variants]
        cand = parsed[(parsed["suffix"] == want_suffix) & (parsed["rnorm"].isin(targets))]
        cand = cand[cand["fld"].isin(col_set)]

        # --- Accept only a unique match; report anything else ---
        if len(cand) == 1:
            col_map[region] = cand.iloc[0]["fld"]
        elif len(cand) > 1:
            unmapped.append((region, want_suffix, f"AMBIGUOUS: {sorted(cand['fld'])}"))
        else:
            pool = parsed[parsed["suffix"] == want_suffix]
            close = sorted({
                t for t in pool["region_text"]
                if _norm(base)[:6] in _norm(t) and side in _norm(t)
            })
            unmapped.append((region, want_suffix, f"closest dictionary text: {close[:5]}"))

    return col_map, unmapped


def report_qc_status(fsx_all, fsx_kept):
    """Report what the QC columns can and cannot do for the retained cohort.

    ADNI exposes OVERALLQC and nine per-lobe QC columns that OASIS-3's export did
    not, but coverage is 9.4% of rows and every populated row sits in ADNI4 /
    FSVER 7.4.1 (STATUS == 'complete'; the other 11135 rows are STATUS ==
    'partial' with QC entirely null). Because the cohort is restricted to 7.2.0,
    no QC value survives to filter on.

    This is reported rather than silently skipped: a QC filter that removes zero
    rows looks identical in the output to a QC filter that was never applied, and
    a reader is entitled to know which one happened.
    """
    print(f"\n[STEP 3] QC filtering")
    print(f"  OVERALLQC values across the full file (before the FSVER restriction):")
    for val, n in fsx_all["OVERALLQC"].value_counts(dropna=False).items():
        label = "<null>" if pd.isna(val) else val
        print(f"    {label}: {n}")

    n_qc_all = fsx_all["OVERALLQC"].notna().sum()
    print(f"  QC coverage, full file: {n_qc_all} / {len(fsx_all)} rows "
          f"({100.0 * n_qc_all / len(fsx_all):.1f}%)")

    # --- Check whether any QC value survived the FSVER restriction ---
    n_qc_kept = fsx_kept["OVERALLQC"].notna().sum()
    print(f"  QC coverage, retained FSVER {FSVER_KEEP} cohort: "
          f"{n_qc_kept} / {len(fsx_kept)} rows "
          f"({100.0 * n_qc_kept / len(fsx_kept):.1f}%)")

    if n_qc_kept == 0:
        print(f"  [N/A] No QC values exist for this cohort — all populated QC rows are")
        print(f"        ADNI4 / FSVER 7.4.1, which the FSVER restriction removed.")
        print(f"        Step 3 drops 0 rows. This is a property of the data release,")
        print(f"        not a filter that passed everything.")
        return fsx_kept, 0

    # --- If a future release populates QC for this cohort, drop hard failures ---
    fail_mask = fsx_kept["OVERALLQC"].isin(["Fail", "Hippocampus Only"])
    n_dropped = int(fail_mask.sum())
    print(f"  Dropping rows with OVERALLQC in ['Fail', 'Hippocampus Only']: {n_dropped}")
    return fsx_kept[~fail_mask].copy(), n_dropped


def deduplicate_scans(df):
    """Keep exactly one imaging row per (subject, scan date).

    Returns (deduplicated df, n_dropped). pipeline.py integrates each patient along
    their own time vector, so two rows sharing a timepoint would present the solver
    with two different states at the same instant.

    Resolution is deterministic rather than positional: prefer 3T, then the lowest
    IMAGEUID. Dropping duplicates on row order alone would let an unrelated change
    in file ordering silently swap which acquisition represents a visit, and with a
    1.5T/3T offset of roughly one control SD that swap is large enough to move
    results.
    """
    # --- Rank the preferred acquisition first within each visit ---
    order = df[FIELD_STRENGTH_COL].map(FIELD_STRENGTH_CODES).fillna(-1.0)
    tmp = df.assign(
        _fs_rank=-order,
        _img=pd.to_numeric(df[IMAGE_ID_COL], errors="coerce").fillna(np.inf),
    ).sort_values([SUBJECT_COL, "_date", "_fs_rank", "_img"], kind="mergesort")

    # --- Keep the first row per visit under that ordering ---
    before = len(tmp)
    kept = tmp.drop_duplicates(subset=[SUBJECT_COL, "_date"], keep="first")
    return kept.drop(columns=["_fs_rank", "_img"]), before - len(kept)


def build_subject_covariates(demo_df):
    """Build a per-subject (reference age, reference date, sex) table.

    Age is reconstructed at any scan date from one anchor point rather than taken
    from the matched clinical visit, because a scan that fails to match a visit
    inside the window would otherwise have no age and be dropped from the w-score
    regression entirely -- discarding a real measurement over a bookkeeping gap.

    Reconstruction is exact, not approximate: within-subject, the change in
    PHC_Age_Diagnosis tracks the change in EXAMDATE with correlation 1.0 and zero
    mean absolute discrepancy across 12381 consecutive visit pairs, so the column
    is age-at-visit and age_ref + elapsed_years recovers it. PHC_Sex is constant
    within every one of the 4742 subjects, so the first non-null value is safe.
    """
    # --- Keep rows that can anchor an age ---
    d = demo_df.dropna(subset=["_date", "_age"]).sort_values([SUBJECT_COL, "_date"])

    # --- Take each subject's earliest anchor ---
    first = d.groupby(SUBJECT_COL).first()
    cov = pd.DataFrame({
        "_age_ref": first["_age"],
        "_date_ref": first["_date"],
    })

    # --- Sex is subject-constant; take the first non-null ---
    sex = (
        demo_df.dropna(subset=[SEX_COL])
        .groupby(SUBJECT_COL)[SEX_COL].first()
    )
    cov["_sex"] = sex
    return cov


def attach_covariates(df, cov):
    """Add exact age-at-scan and a 0/1 sex indicator to every scan row.

    Sex is recoded from ADNI's 1/2 to 0/1 so it enters the regression as a clean
    indicator; the intercept then means "the reference sex at age 0" rather than
    an uninterpretable blend, and the coefficient is a straight group difference.
    """
    # --- Reconstruct age at the scan date from the subject's anchor ---
    age_ref = df[SUBJECT_COL].map(cov["_age_ref"])
    date_ref = df[SUBJECT_COL].map(cov["_date_ref"])
    elapsed_years = (df["_date"] - date_ref).dt.days / 365.25
    df["_age_at_scan"] = age_ref + elapsed_years

    # --- Recode sex 1/2 -> 0/1, leaving anything unexpected as NaN ---
    raw_sex = df[SUBJECT_COL].map(cov["_sex"])
    df["_sex01"] = raw_sex.map({1: 0.0, 2: 1.0})

    # --- Recode field strength 1.5T/3T -> 0/1, leaving anything unexpected as NaN ---
    df["_field3t"] = df[FIELD_STRENGTH_COL].map(FIELD_STRENGTH_CODES)
    return df


def match_diagnosis_to_scans(df, demo_df, window_days):
    """Label every scan as control, Alzheimer's, or neither.

    Returns (control_mask, ad_mask, ad_direct_mask, ad_forward_mask), aligned to df.

    Each scan is matched to that subject's nearest dated clinical visit within
    window_days, on real calendar dates on both sides. A diagnosis is not fixed --
    normal at enrolment, MCI four years later, dementia four years after that -- so
    taking a subject's first or latest record would mislabel most of their scans.

    Once a subject has a confirmed dementia visit, the AD label is forward-filled
    to their LATER scans that found no direct match. Propagation is strictly
    forward: AD does not reverse, but an earlier scan must never be relabelled by a
    later diagnosis, because at that date the subject may genuinely not have met
    the criteria. Forward-fill applies only where there is NO direct match, so a
    scan that directly matched a cognitively-normal visit is never overwritten by a
    later diagnosis, and the control and AD masks cannot both be true for one row.

    The two AD routes are returned separately because a real in-window visit is
    stronger evidence than a forward-filled label, and the funnel reports them apart.
    """
    # --- Sort both sides by date for the as-of merge ---
    left = (
        df[[SUBJECT_COL, "_date"]]
        .reset_index()
        .dropna(subset=["_date"])
        .sort_values("_date")
    )
    right = (
        demo_df.dropna(subset=["_date", DIAGNOSIS_COL])
        .sort_values("_date")
    )

    # --- Match each scan to the nearest clinical visit within the window ---
    merged = pd.merge_asof(
        left,
        right[[SUBJECT_COL, "_date", DIAGNOSIS_COL]],
        on="_date",
        by=SUBJECT_COL,
        direction="nearest",
        tolerance=pd.Timedelta(days=window_days),
    ).set_index("index").sort_index()

    matched_dx = merged[DIAGNOSIS_COL].reindex(df.index)

    # --- Read the direct labels; an unmatched scan is neither ---
    control_mask = (matched_dx == CONTROL_LABEL).fillna(False)
    ad_direct_mask = (matched_dx == AD_LABEL).fillna(False)

    # --- Find each subject's earliest confirmed dementia date ---
    first_ad_date = (
        demo_df.loc[demo_df[DIAGNOSIS_COL] == AD_LABEL]
        .dropna(subset=["_date"])
        .groupby(SUBJECT_COL)["_date"].min()
    )
    subj_first_ad = df[SUBJECT_COL].map(first_ad_date)

    # --- Forward-fill AD only to later scans that matched nothing at all ---
    ad_forward_mask = (
        matched_dx.isna()
        & subj_first_ad.notna()
        & (df["_date"] >= subj_first_ad)
    ).fillna(False)

    ad_mask = ad_direct_mask | ad_forward_mask
    return control_mask, ad_mask, ad_direct_mask, ad_forward_mask


def report_window_counts(df, window_days, ad_mask, ad_direct_mask, ad_forward_mask):
    """Print patient and scan counts for one choice of matching window.

    "Patients with 2+ visits" is the number that matters: a single scan carries no
    change over time for the model to fit. A window whose labels come mostly from
    forward-fill rather than real nearby visits is weaker evidence, so that case is
    flagged rather than reported as a flat total.
    """
    ad_subjects = df.loc[ad_mask, SUBJECT_COL]
    n_ad_rows = int(ad_mask.sum())
    n_multi = int((ad_subjects.value_counts() >= 2).sum())

    print(f"\n  --- window = +/-{window_days} days ---")
    print(f"    AD-labeled scans: {n_ad_rows}  (direct: {int(ad_direct_mask.sum())}, "
          f"forward-filled: {int(ad_forward_mask.sum())})")
    print(f"    AD patients (>=1 scan): {ad_subjects.nunique()}")
    print(f"    AD patients (>=2 scans): {n_multi}")

    if n_ad_rows > 0:
        fwd_share = 100.0 * int(ad_forward_mask.sum()) / n_ad_rows
        if fwd_share > 50.0:
            print(f"    [FLAG] {fwd_share:.0f}% of AD-labeled scans came from forward-fill,")
            print(f"           not a direct in-window match — treat this count with caution.")


def compute_wscores_adjusted(df, col_map, control_mask, icv=False):
    """Convert every raw measurement to an AGE-, SEX- AND FIELD-STRENGTH-ADJUSTED w-score.

    THIS FUNCTION IS COVARIATE-ADJUSTED. prep_oasis.compute_wscores is NOT -- it
    computes a plain z-score, (value - control mean) / control SD, a disclosed
    limitation of that pipeline forced by OASIS-3's export carrying no usable
    covariates. The names are kept distinct on purpose: the two produce different
    numbers from the same input and must never be treated as interchangeable.

    Per region, the procedure is:
      1. Among CONTROLS only, fit  value ~ 1 + age + sex + field_strength
         by least squares.
      2. For EVERY scan, control and patient alike, take the residual
         value - predicted(their own age, sex and field strength).
      3. Divide by the standard deviation of the CONTROL residuals.

    Field strength is in the model because the 1.5T/3T offset is roughly the size
    of one control SD and 229 subjects cross it mid-trajectory; see
    FIELD_STRENGTH_COL for why it is adjusted here rather than filtered out the way
    FreeSurfer version was.

    Fitting on controls only is what makes this a w-score rather than a residual
    z-score. The reference surface is "what a cognitively normal person of this age
    and sex looks like", so a patient's score measures deviation from healthy
    ageing rather than deviation from a mixed population whose own mean is dragged
    down by the disease being measured.

    Sign convention is unchanged from prep_oasis: cortical thickness and
    subcortical volume both DECREASE with atrophy, so more atrophy is a more
    NEGATIVE w-score. These are raw, unflipped scores. The flip to the model's
    "larger = sicker" scale happens downstream in atrophy_score_normalize.

    Three guard rails warn rather than fail silently: fewer than 5 controls leaves
    the fit unstable, a rank-deficient design means the covariates could not be
    separated, and a near-zero residual SD would make the division explode.
    """
    result = pd.DataFrame(index=df.index, columns=REGION_ORDER, dtype=np.float64)

    # --- Build the design matrix once; it is the same for every region ---
    age = pd.to_numeric(df["_age_at_scan"], errors="coerce").values.astype(np.float64)
    sex = pd.to_numeric(df["_sex01"], errors="coerce").values.astype(np.float64)
    field = pd.to_numeric(df["_field3t"], errors="coerce").values.astype(np.float64)
    X = np.column_stack([np.ones_like(age), age, sex, field])
    n_terms = X.shape[1]
    covariates_ok = np.isfinite(age) & np.isfinite(sex) & np.isfinite(field)
    if icv:
        head = pd.to_numeric(df["_icv"], errors="coerce").values.astype(np.float64)
        X = np.column_stack([X, head])
        n_terms = X.shape[1]
        covariates_ok = covariates_ok & np.isfinite(head)

    ctrl_arr = control_mask.values.astype(bool)
    n_warn = 0
    age_slopes = []
    field_effects = []

    for target_region, source_col in col_map.items():
        y = pd.to_numeric(df[source_col], errors="coerce").values.astype(np.float64)

        # --- Controls usable for the fit need a value and both covariates ---
        fit_rows = ctrl_arr & covariates_ok & np.isfinite(y)
        n_fit = int(fit_rows.sum())

        if n_fit < 5:
            print(f"  WARNING: only {n_fit} usable controls for {target_region} — "
                  f"adjusted w-score unreliable")
            n_warn += 1
        if n_fit == 0:
            result[target_region] = np.nan
            continue

        # --- Check the covariates are separable before trusting the fit ---
        Xc = X[fit_rows]
        if np.linalg.matrix_rank(Xc) < n_terms:
            print(f"  WARNING: rank-deficient design for {target_region} — "
                  f"age, sex and field strength not separable in the control set")
            n_warn += 1

        # --- Fit the healthy-ageing surface on controls only ---
        beta, *_ = np.linalg.lstsq(Xc, y[fit_rows], rcond=None)
        age_slopes.append(beta[1])

        # --- Residual for every scan, against its own age and sex ---
        resid = y - X @ beta
        resid[~covariates_ok] = np.nan

        # --- Scale by the control residual spread ---
        ctrl_resid = resid[fit_rows]
        resid_sd = float(np.std(ctrl_resid))

        if resid_sd < 1e-6:
            print(f"  WARNING: near-zero control residual SD for {target_region} — "
                  f"w-score undefined, filling 0")
            result[target_region] = 0.0
            n_warn += 1
        else:
            result[target_region] = resid / resid_sd
            # Standardised so thickness (mm) and volume (mm3) regions are comparable
            field_effects.append(abs(beta[3]) / resid_sd)

    # --- Report how big the scanner offset was, in w-score units ---
    if field_effects:
        fe = np.asarray(field_effects, dtype=np.float64)
        print(f"  Field-strength offset removed (|3T - 1.5T| in control-SD units): "
              f"median={np.median(fe):.2f}, max={fe.max():.2f} across "
              f"{len(fe)} regions")

    # --- Sanity check: healthy ageing should shrink most regions ---
    if age_slopes:
        slopes = np.asarray(age_slopes, dtype=np.float64)
        n_neg = int((slopes < 0).sum())
        print(f"  Age coefficient negative (region shrinks with age, as expected) in "
              f"{n_neg} / {len(slopes)} regions")
        if n_neg < 0.5 * len(slopes):
            print(f"  [FLAG] Fewer than half the regions shrink with age — check the "
                  f"age covariate before trusting these adjustments.")

    print(f"  Regions fitted: {len(col_map)}, warnings raised: {n_warn}")
    return result


def match_mci_to_scans(df, demo_df, window_days):
    """Return a boolean mask of scans that DIRECTLY matched an MCI clinical visit.

    Deliberately a separate function rather than a fourth return value from
    match_diagnosis_to_scans: that function is verified and feeds the existing
    544-patient output, and widening its signature would put every caller of a
    working codepath at risk for a cohort that is still a proposal. The as-of merge
    is repeated here rather than shared for the same reason.

    Direct matches only -- there is deliberately no forward-fill counterpart of the
    AD rule. AD is terminal, so carrying it forward to unmatched later scans is
    sound; MCI is not, because a subject who was MCI in 2011 may be demented by
    2014, and forward-filling would relabel those later scans as early-stage exactly
    when they have stopped being early-stage.
    """
    # --- Sort both sides by date for the as-of merge ---
    left = (
        df[[SUBJECT_COL, "_date"]]
        .reset_index()
        .dropna(subset=["_date"])
        .sort_values("_date")
    )
    right = (
        demo_df.dropna(subset=["_date", DIAGNOSIS_COL])
        .sort_values("_date")
    )

    # --- Match each scan to the nearest clinical visit within the window ---
    merged = pd.merge_asof(
        left,
        right[[SUBJECT_COL, "_date", DIAGNOSIS_COL]],
        on="_date",
        by=SUBJECT_COL,
        direction="nearest",
        tolerance=pd.Timedelta(days=window_days),
    ).set_index("index").sort_index()

    return (merged[DIAGNOSIS_COL].reindex(df.index) == MCI_LABEL).fillna(False)


def years_since_first_ad(df, demo_df):
    """Return each scan's age, in years, relative to that subject's first AD visit.

    NaN where the subject has no dated dementia visit at all. Negative where the
    scan predates it -- possible because a scan is AD-labelled by a nearest-visit
    match within +/-WINDOW_DAYS, so a scan up to a year BEFORE the first recorded
    dementia visit can still carry the label. Those are kept by any window
    `<= X`: a scan taken before the diagnosis is earlier-stage, not later.

    The first-diagnosis date is computed exactly as Step 6's forward-fill rule
    computes it, so the two cannot drift apart.
    """
    # --- Same first-AD-date derivation the forward-fill rule uses ---
    first_ad_date = (
        demo_df.loc[demo_df[DIAGNOSIS_COL] == AD_LABEL]
        .dropna(subset=["_date"])
        .groupby(SUBJECT_COL)["_date"].min()
    )
    return (df["_date"] - df[SUBJECT_COL].map(first_ad_date)).dt.days / 365.25


def report_stage_distribution(df, demo_df, ad_mask):
    """Print how far into diagnosed disease the current AD cohort's scans sit.

    This is the evidence STAGE_WINDOW_YEARS is chosen against, so it prints on every
    stage-matched build rather than being a one-off analysis: if a future ADNI
    release shifts this distribution, the window's justification has to be re-read
    rather than silently inherited.
    """
    ys = years_since_first_ad(df, demo_df)[ad_mask].dropna()
    print(f"\n[STAGE DISTRIBUTION] years since first confirmed AD diagnosis")
    print(f"  AD-labelled scans with a dated first-AD visit: {len(ys)}")
    if len(ys) == 0:
        print(f"  [STOP-WORTHY] no dated first-AD visits -- window cannot be applied")
        return ys
    q = np.percentile(ys, [0, 25, 50, 75, 90, 100])
    for name, v in zip(["min", "25th pct", "median", "75th pct", "90th pct", "max"], q):
        print(f"    {name:<9} {v:8.3f} yr")
    print(f"    {'mean':<9} {ys.mean():8.3f} yr")
    print(f"  scans at or before the first AD visit (<= 0 yr): "
          f"{int((ys <= 0).sum())} ({100.0 * (ys <= 0).mean():.1f}%)")
    for b in [1, 2, 3, 4, 5]:
        print(f"  scans within {b} yr: {int((ys <= b).sum()):5d} "
              f"({100.0 * (ys <= b).mean():5.1f}%)")
    return ys


def load_amyloid_status():
    """Load amyloid PET as (rid, date, status) rows, or None after printing a [STOP].

    Sorted by (rid, date) with a stable sort, so a patient's scans are always
    considered oldest-first and the nearest-scan tie-break below is deterministic.
    """
    if not AMY_CSV.exists():
        print(f"  [STOP] {AMY_CSV.name} not found in '{ADNI_DIR.name}/'. The "
              f"stage-matched cohort requires amyloid PET to confirm its MCI-only "
              f"patients — download UCBERKELEY_AMY_6MM from LONI, or re-run without "
              f"--stage-matched to build only {OUT_CSV.name}.")
        return None

    amy = pd.read_csv(AMY_CSV, low_memory=False)
    missing = [c for c in (AMY_SUBJECT_COL, AMY_DATE_COL, AMY_STATUS_COL)
               if c not in amy.columns]
    if missing:
        print(f"  [STOP] {AMY_CSV.name} has no column(s) {missing} — wrong file?")
        return None

    out = pd.DataFrame({
        "rid": pd.to_numeric(amy[AMY_SUBJECT_COL], errors="coerce"),
        "date": pd.to_datetime(amy[AMY_DATE_COL], errors="coerce"),
        "status": pd.to_numeric(amy[AMY_STATUS_COL], errors="coerce"),
    })
    before = len(out)
    out = out.dropna()

    # --- A non-binary status would mean this is not the column we think it is ---
    bad = sorted(set(out["status"].unique()) - {0.0, 1.0})
    if bad:
        print(f"  [STOP] {AMY_STATUS_COL} holds non-binary values {bad[:5]} — "
              f"expected 0/1 positivity calls.")
        return None

    out = out.sort_values(["rid", "date"], kind="mergesort").reset_index(drop=True)
    print(f"  Amyloid PET: {len(out)} usable scans over {out['rid'].nunique()} "
          f"subjects ({before - len(out)} rows dropped for a missing rid/date/status)")
    return out


def amyloid_confirm_mci_only(fsx, keep_mask, early_ad_mask):
    """Drop MCI-only patients without confirmed AD pathology; return a narrowed mask.

    Returns None if the PET file is unusable, so the caller stops rather than
    silently writing an unfiltered cohort.

    WHO THIS APPLIES TO. Only patients who are MCI at every one of their in-cohort
    scans. A patient who also contributes an early-AD scan -- a converter, or an
    early-AD-only case -- keeps their clinical diagnosis and is never dropped here.
    That asymmetry is deliberate and is the whole reason this is safe: PET coverage
    in this cohort runs BACKWARDS to disease stage (79.5% of MCI-only patients hold a
    scan, against 56.7% of converters and 47.5% of early-AD-only patients), so
    requiring PET of everybody would preferentially delete the late-stage end and
    re-skew the very stage distribution this cohort exists to control. Converters and
    early-AD patients are also 86-89% amyloid-positive where measured, so the filter
    would buy little there even at full coverage.

    WHICH SCAN'S STATUS. The PET nearest the patient's first IN-COHORT scan, within
    AMYLOID_MATCH_DAYS, NOT "positive at any point". The cohort's claim is about the
    pathology present during the window being modelled: a patient first confirmed
    years later may have been pre-pathological across all their training scans, which
    is the same temporal-validity failure the stage window itself exists to prevent.
    Ever-positive would also lean on amyloid positivity being irreversible, and from
    ADNI4 onward that is no longer safe -- anti-amyloid therapy actively clears it.

    UNTESTED PATIENTS ARE DROPPED, not kept. Measured on this cohort, an MCI patient
    is only 44.8% likely to be amyloid-positive under this rule, so retaining the
    unconfirmed ones would re-admit most of the dilution the filter exists to remove.

    RESIDUAL CAVEAT, not handled here: the same anti-amyloid therapy that makes
    ever-positive unsafe can also drive a genuinely AD patient's PET NEGATIVE after
    treatment, and such a patient is dropped by this rule. Quantifying that needs the
    ANTIAMYTX table (RID, TXREC, STARTDATE, ENDDATE), which is not among the local
    ADNI files. Until it is, this filter is known to be conservative in that one
    direction and the count below is a lower bound on eligible patients.
    """
    amy = load_amyloid_status()
    if amy is None:
        return None

    sel = fsx[keep_mask]
    rid = sel[SUBJECT_COL].astype(int)
    is_ad_scan = early_ad_mask.loc[sel.index]

    # --- Classify each patient by which scan classes they contribute ---
    per_patient = pd.DataFrame({
        "any_ad": is_ad_scan.groupby(rid).any(),
        "any_mci": (~is_ad_scan).groupby(rid).any(),
        "first_scan": sel["_date"].groupby(rid).min(),
    })
    mci_only = per_patient["any_mci"] & ~per_patient["any_ad"]
    converter = per_patient["any_mci"] & per_patient["any_ad"]
    ad_only = ~per_patient["any_mci"] & per_patient["any_ad"]

    # --- Read each MCI-only patient's status at the PET nearest their first scan ---
    amy_by_rid = {r: g for r, g in amy.groupby("rid")}
    tol = pd.Timedelta(days=AMYLOID_MATCH_DAYS)
    positive, negative, no_pet, out_of_window = [], [], [], []
    for r in per_patient.index[mci_only]:
        g = amy_by_rid.get(r)
        if g is None:
            no_pet.append(r)
            continue
        delta = (g["date"] - per_patient.at[r, "first_scan"]).abs()
        within = delta <= tol
        if not within.any():
            out_of_window.append(r)
            continue
        if g.loc[delta[within].idxmin(), "status"] == 1.0:
            positive.append(r)
        else:
            negative.append(r)

    # --- Keep every non-MCI-only patient, plus the confirmed MCI ones ---
    keep_patients = set(per_patient.index[~mci_only]) | set(positive)
    narrowed = keep_mask & fsx[SUBJECT_COL].astype(int).isin(keep_patients)

    n_mci = int(mci_only.sum())
    print(f"\n[AMYLOID CONFIRMATION] MCI-only patients, PET nearest the first "
          f"in-cohort scan within +/-{AMYLOID_MATCH_DAYS} days")
    print(f"  MCI-only patients:                          {n_mci}")
    print(f"    amyloid-positive       -> kept:           {len(positive)} "
          f"({100.0 * len(positive) / max(n_mci, 1):.1f}%)")
    print(f"    amyloid-negative       -> dropped:        {len(negative)}")
    print(f"    PET outside the window -> dropped:        {len(out_of_window)}")
    print(f"    no PET at all          -> dropped:        {len(no_pet)}")
    print(f"  Converters (kept on clinical diagnosis):    {int(converter.sum())}")
    print(f"  Early-AD only (kept on clinical diagnosis): {int(ad_only.sum())}")
    print(f"  Patients retained:                          {len(keep_patients)} "
          f"of {len(per_patient)}")
    print(f"  Scans retained:                             {int(narrowed.sum())} "
          f"of {int(keep_mask.sum())}")
    return narrowed


def build_stage_matched_cohort(fsx, demo, wscores, ad_mask, window_years):
    """Write Ad_atrophy_ADNI_early.csv: MCI scans plus early-AD scans only.

    Returns the saved DataFrame. The cohort is MCI-labelled scans, plus AD-labelled
    scans falling within `window_years` of that patient's first confirmed AD
    diagnosis -- the stage slice PPMI actually enrols, so a model trained here is
    fitted on the same part of the disease course it will later be transferred onto.

    Patients who are MCI at every in-cohort scan are then additionally required to
    carry an amyloid-positive PET near their first in-cohort scan, because clinical
    MCI without AD pathology is not early AD at all: measured here, only 44.8% of
    them are amyloid-positive. amyloid_confirm_mci_only does that and documents why
    the requirement is applied to those patients and not to the others.

    Why this cohort exists: a training set weighted toward long-diagnosed patients
    rewards "predict no change", because late-stage scans genuinely change little
    between visits. That shortcut then scores well on early-stage PD patients for a
    reason that has nothing to do with the model understanding PD, which would make
    a transfer result look good while being empty. Restricting the stage range
    removes the easiest way to learn the shortcut; pipeline.check_beats_persistence_margin
    is the separate check for whether it was learned anyway.

    MEASURED RESULT [2026-08-23]: persistence's own error on the stage-matched
    cohort's held-out set was 16.8% lower than on the full cohort's (t>0 Huber
    0.002945 on 884 stage-matched patients vs 0.003541 on 544 full). The two held-out
    sets come from different cohorts, so this is not a controlled comparison. It is
    consistent with the stage-matched cohort holding milder patients plus the clip
    at 0, and it does not show that late-stage patients carry more signal. The
    predict-no-change rationale above is therefore neither confirmed nor refuted by
    it. The cohort is retained for PPMI stage comparability. See LIMITATIONS.md.

    The paragraph above is left in place rather than deleted, so the record shows
    what was believed and why it was reasonable. Same principle as the retracted
    "caution mechanism" framing from OASIS-3.

    The w-scores are NOT recomputed. `wscores` is the same control-fitted surface the
    main cohort uses, so a scan appearing in both files carries an identical value in
    both and the two cohorts stay on one scale. time_years likewise keeps the main
    build's origin -- each subject's first retained scan of any label -- so a given
    scan has the same timestamp in both files. Re-basing to the first in-cohort scan
    would silently shift the same patient's trajectory between the two.

    This never reads or writes OUT_CSV.
    """
    # --- Label the two admissible scan classes ---
    mci_mask = match_mci_to_scans(fsx, demo, WINDOW_DAYS)
    ys = years_since_first_ad(fsx, demo)
    early_ad_mask = ad_mask & (ys <= window_years).fillna(False)
    keep_mask = mci_mask | early_ad_mask

    print(f"\n[STAGE-MATCHED COHORT] window = {window_years} yr after first AD diagnosis")
    print(f"  MCI-labelled scans (direct match only):     {int(mci_mask.sum())}")
    print(f"  AD-labelled scans within the window:        {int(early_ad_mask.sum())} "
          f"of {int(ad_mask.sum())} AD-labelled")
    print(f"  scans in both classes (MCI and early-AD):   {int((mci_mask & early_ad_mask).sum())}")
    print(f"  total scans selected:                       {int(keep_mask.sum())}")

    if int(keep_mask.sum()) == 0:
        print(f"  [STOP] no scans selected -- nothing written.")
        return None

    # --- Require confirmed AD pathology of the MCI-only patients ---
    keep_mask = amyloid_confirm_mci_only(fsx, keep_mask, early_ad_mask)
    if keep_mask is None or int(keep_mask.sum()) == 0:
        print(f"  [STOP] no scans survived amyloid confirmation -- nothing written.")
        return None

    # --- Assemble in the column order pipeline.py expects ---
    sel = fsx[keep_mask].copy()
    sel_w = wscores[keep_mask].copy()
    first_scan = fsx.groupby(SUBJECT_COL)["_date"].min()

    out_df = pd.DataFrame()
    out_df["patient_id"] = ("ADNI" + sel[SUBJECT_COL].astype(int).astype(str)).values
    out_df["time_years"] = (
        (sel["_date"] - sel[SUBJECT_COL].map(first_scan)).dt.days / 365.25
    ).values
    out_df["_stage_class"] = np.where(early_ad_mask.loc[sel.index], "early_AD", "MCI")
    for region in REGION_ORDER:
        out_df[region] = sel_w[region].values

    # --- Drop any scan missing a w-score in any region ---
    before = len(out_df)
    out_df = out_df.dropna()
    if before != len(out_df):
        print(f"  Dropped {before - len(out_df)} scans with an incomplete w-score row")

    # --- Backstop: deduplicate_scans should already guarantee this ---
    before = len(out_df)
    out_df = out_df.drop_duplicates(subset=["patient_id", "time_years"], keep="first")
    if before != len(out_df):
        print(f"  [FLAG] {before - len(out_df)} duplicate (patient_id, time_years) rows "
              f"survived deduplicate_scans -- investigate, this should be 0")

    out_df = out_df.sort_values(["patient_id", "time_years"]).reset_index(drop=True)

    # --- Funnel, in the same shape as the main build's ---
    counts = out_df["patient_id"].value_counts()
    n_2plus = int((counts >= 2).sum())
    scans_2plus = int(counts[counts >= 2].sum())
    print(f"\n[STAGE-MATCHED FUNNEL]")
    print(f"  1. Scans retained:                                 {len(out_df)}")
    print(f"     of which MCI:                                   "
          f"{int((out_df['_stage_class'] == 'MCI').sum())}")
    print(f"     of which early AD:                              "
          f"{int((out_df['_stage_class'] == 'early_AD').sum())}")
    print(f"  2. Patients with >=1 scan:                         {len(counts)}")
    print(f"  3. Patients with 2+ timepoints (usable by model):  {n_2plus} "
          f"({100.0 * n_2plus / max(len(counts), 1):.1f}% of stage 2)")
    print(f"  4. Scans belonging to those patients:              {scans_2plus}")
    print(f"  Timepoints per patient: min={counts.min()}, max={counts.max()}, "
          f"mean={counts.mean():.1f}")
    print(f"  Time range (years): {out_df['time_years'].min():.1f} - "
          f"{out_df['time_years'].max():.1f}")

    # --- Save, refusing to touch either verified output ---
    out_df = out_df.drop(columns=["_stage_class"])
    REAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_CSV_EARLY.name in ("Ad_atrophy_real.csv", OUT_CSV.name):
        print(f"  [STOP] Refusing to write to a verified output filename.")
        return None

    out_df.to_csv(OUT_CSV_EARLY, index=False)
    print(f"\n[SAVED] {OUT_CSV_EARLY}")
    print(f"  {out_df.shape[0]} rows x {out_df.shape[1]} columns")
    print(f"  Column order matches REGION_ORDER: "
          f"{list(out_df.columns[2:]) == REGION_ORDER}")
    print(f"  {OUT_CSV.name} and OASIS-3's Ad_atrophy_real.csv are untouched.")
    return out_df


def report_funnel(df, ad_mask, ad_direct_mask, ad_forward_mask, out_df):
    """Print the subject funnel and compare retention against OASIS-3.

    Mirrors prep_oasis.py's reporting so the two cohorts can be read side by side.
    The final stage counts subjects surviving into the saved file, after rows with
    any missing region were dropped, because that is the number the model actually
    sees -- reporting the pre-drop count would overstate what was delivered.
    """
    print(f"\n[STEP 7] Subject funnel")

    # --- Stage 1: every subject in the retained imaging cohort ---
    n_total = df[SUBJECT_COL].nunique()
    print(f"  1. Subjects in FSVER {FSVER_KEEP} imaging cohort:        {n_total}")

    # --- Stage 2: subjects ever carrying an AD label ---
    ad_subjects = df.loc[ad_mask, SUBJECT_COL]
    n_ad_ever = ad_subjects.nunique()
    print(f"  2. Subjects ever AD-labeled:                       {n_ad_ever} "
          f"({100.0 * n_ad_ever / max(n_total, 1):.1f}% of stage 1)")

    # --- Stage 3: of those, subjects with 2+ scans of any kind ---
    scans_per_subject = df[SUBJECT_COL].value_counts()
    ad_ever_ids = set(ad_subjects.unique())
    n_ad_2plus_scans = int(
        (scans_per_subject.loc[list(ad_ever_ids)] >= 2).sum()
    ) if ad_ever_ids else 0
    print(f"  3. ...of which with 2+ scans (any label):           {n_ad_2plus_scans} "
          f"({100.0 * n_ad_2plus_scans / max(n_ad_ever, 1):.1f}% of stage 2)")

    # --- Stage 4: subjects with 2+ AD-labeled scans in the saved file ---
    final_counts = out_df["patient_id"].value_counts()
    n_final_1plus = int((final_counts >= 1).sum())
    n_final_2plus = int((final_counts >= 2).sum())
    print(f"  4. ...with 2+ AD-labeled scans in the saved file:   {n_final_2plus} "
          f"({100.0 * n_final_2plus / max(n_ad_ever, 1):.1f}% of stage 2)")

    # --- Compare against OASIS-3's published retention ---
    adni_rate = 100.0 * n_final_2plus / max(n_final_1plus, 1)
    oasis_rate = 100.0 * OASIS_AD_MULTIVISIT / OASIS_AD_PATIENTS
    print(f"\n  Retention (AD patients with 2+ scans / AD patients with >=1 scan):")
    print(f"    OASIS-3: {OASIS_AD_MULTIVISIT} / {OASIS_AD_PATIENTS} = {oasis_rate:.1f}%")
    print(f"    ADNI:    {n_final_2plus} / {n_final_1plus} = {adni_rate:.1f}%")

    delta = adni_rate - oasis_rate
    if delta >= 10.0:
        print(f"    -> ADNI retention is MEANINGFULLY HIGHER (+{delta:.1f} points), "
              f"consistent with")
        print(f"       ADNI being longitudinal by design.")
    elif delta <= -10.0:
        print(f"    -> ADNI retention is MEANINGFULLY LOWER ({delta:.1f} points) — "
              f"unexpected for a")
        print(f"       longitudinal-by-design study; investigate before relying on this cohort.")
    else:
        print(f"    -> Retention is COMPARABLE ({delta:+.1f} points). ADNI's longitudinal")
        print(f"       design did NOT translate into a materially higher rate here.")

    print(f"\n  Usable patients delivered to the model (2+ timepoints): {n_final_2plus}")
    print(f"    vs OASIS-3's {OASIS_AD_MULTIVISIT} — "
          f"{n_final_2plus / max(OASIS_AD_MULTIVISIT, 1):.1f}x")


def main(build_stage_matched=False, icv=False):
    """Run the conversion: raw ADNI files in, one model-ready CSV out.

    Every stage that can go wrong prints [STOP] and returns early rather than
    continuing on bad data. The region-order check runs first because nothing after
    it is valid if the orders disagree.

    build_stage_matched is opt-in (--stage-matched) and defaults to off, so the
    default run produces exactly the file it always did. When on, it additionally
    writes OUT_CSV_EARLY from the same w-scores and masks computed here; OUT_CSV is
    written either way and is never re-read or modified by that path.
    """
    print("=" * 66)
    print("prep_adni.py — ADNI FreeSurfer 7.x preprocessor (separate from OASIS-3)")
    print("=" * 66)

    # --- Check our region order matches the project's canonical one ---
    with open(CONFIG_DIR / "ground_truth_params.json") as f:
        gt = json.load(f)
    if gt["region_order"] != REGION_ORDER:
        print("[STOP] REGION_ORDER does not match ground_truth_params.json")
        return
    print(f"[OK] Region order matches ground_truth_params.json (82 regions)")

    # --- Confirm every input file is present before doing any work ---
    required = [FSX_CSV, DEMO_CSV, DATADIC_CSV]
    # --- The PET file is required only by --stage-matched; fail before the work ---
    if build_stage_matched:
        required.append(AMY_CSV)
    for p in required:
        if not p.exists():
            print(f"[STOP] Missing input file: {p}")
            return

    # ---------------------------------------------------------------- load
    print(f"\nLoading ADNI inputs ...")
    fsx_all = pd.read_csv(FSX_CSV, low_memory=False)
    if icv and (ADNI_ICV_COLUMN is None or ADNI_ICV_COLUMN not in fsx_all.columns):
        print("[STOP] --icv needs ADNI_ICV_COLUMN set to a column of the imaging table.")
        return
    demo = pd.read_csv(DEMO_CSV, low_memory=False)
    datadic = pd.read_csv(DATADIC_CSV, low_memory=False)
    print(f"  UCSFFSX7:        {fsx_all.shape}")
    print(f"  ADSP_PHC_DEMODX: {demo.shape}")
    print(f"  DATADIC:         {datadic.shape}")

    # ---------------------------------------------------------------- step 1
    print(f"\n[STEP 1] Assumption checks")

    # --- 1a: is the diagnosis per-visit, or already baseline-copied-forward? ---
    dx_per_rid = demo.groupby(SUBJECT_COL)[DIAGNOSIS_COL].nunique(dropna=True)
    n_varying = int((dx_per_rid >= 2).sum())
    n_single = int((dx_per_rid == 1).sum())
    n_none = int((dx_per_rid == 0).sum())
    print(f"  1a. {DIAGNOSIS_COL} distinct values per subject:")
    print(f"      2+ distinct (diagnosis changes over time): {n_varying}")
    print(f"      exactly 1 distinct:                        {n_single}")
    print(f"      no non-null value:                         {n_none}")
    if n_varying == 0:
        print(f"  [STOP] {DIAGNOSIS_COL} never varies within a subject — it is not")
        print(f"         per-visit, and the date join below would be meaningless.")
        return
    print(f"      [OK] per-visit confirmed")
    print(f"      value counts: "
          f"{dict(demo[DIAGNOSIS_COL].value_counts(dropna=False).items())}")

    # --- 1b: is the FreeSurfer version consistent? ---
    print(f"  1b. {FSVER_COL} value counts: "
          f"{dict(fsx_all[FSVER_COL].value_counts(dropna=False).items())}")
    n_versions = fsx_all[FSVER_COL].nunique(dropna=True)
    if n_versions > 1:
        print(f"      [WARNING] {n_versions} FreeSurfer versions present — NOT consistent.")
        crosstab = pd.crosstab(fsx_all[FSVER_COL], fsx_all["PHASE"])
        print(f"      FSVER x PHASE:")
        for line in crosstab.to_string().splitlines():
            print(f"        {line}")
        by_ver = fsx_all.groupby(FSVER_COL)[SUBJECT_COL].apply(lambda s: set(s.dropna()))
        if FSVER_KEEP in by_ver.index:
            others = set().union(*[v for k, v in by_ver.items() if k != FSVER_KEEP])
            n_span = len(by_ver.loc[FSVER_KEEP] & others)
            print(f"      Subjects with scans under more than one version: {n_span}")
            print(f"      -> restricting to {FSVER_KEEP} (see FSVER_KEEP for the reasoning)")

    # --- 1c: does RID actually join the two files? ---
    fsx_rids = set(fsx_all[SUBJECT_COL].dropna().unique())
    demo_rids = set(demo[SUBJECT_COL].dropna().unique())
    overlap = fsx_rids & demo_rids
    print(f"  1c. RID overlap between the two files:")
    print(f"      UCSFFSX7 subjects:        {len(fsx_rids)}")
    print(f"      ADSP_PHC_DEMODX subjects: {len(demo_rids)}")
    print(f"      in both:                  {len(overlap)}")
    print(f"      fraction of UCSFFSX7 subjects found in demo: "
          f"{100.0 * len(overlap) / max(len(fsx_rids), 1):.1f}%")
    print(f"      fraction of demo subjects found in UCSFFSX7: "
          f"{100.0 * len(overlap) / max(len(demo_rids), 1):.1f}%")
    if len(overlap) < 0.5 * len(fsx_rids):
        print(f"  [STOP] Fewer than half the imaging subjects appear in the demographics")
        print(f"         file — RID is not a usable join key.")
        return
    print(f"      [OK] RID confirmed as the join key")

    # ---------------------------------------------------------------- step 2
    print(f"\n[STEP 2] Region mapping from the data dictionary")
    parsed, n_dict_rows, unparsed_flds = parse_datadic(datadic)
    print(f"  DATADIC columns: {list(datadic.columns)}")
    print(f"  ST-code rows for TBLNAME == {DATADIC_TABLE}: {n_dict_rows}")
    print(f"  parsed by the '<measure> (<stats>) of <Region>' pattern: {len(parsed)}")
    if unparsed_flds:
        print(f"  unparsed field names: {unparsed_flds[:10]}")
    print(f"  measure phrases by suffix:")
    for (suf, meas), n in parsed.groupby(["suffix", "measure"]).size().items():
        print(f"    {suf}: {meas} ({n})")

    col_map, unmapped = build_region_map(parsed, fsx_all.columns)
    print(f"  Mapped: {len(col_map)} / 82 regions "
          f"(cortical -> {CORTICAL_SUFFIX}, subcortical -> {SUBCORTICAL_SUFFIX})")

    # --- Stop on any unmapped region rather than guessing a code ---
    if unmapped:
        print(f"\n  [STOP] Could not map {len(unmapped)} regions:")
        for region, suffix, info in unmapped[:15]:
            print(f"    {region} (wanted suffix {suffix}) — {info}")
        print(f"\n  Fix: extend SUBCORTICAL_VARIANTS / CORTICAL_VARIANTS at the top")
        print(f"  of this script with the correct ADNI spelling, then re-run.")
        return

    # --- A duplicate ST-code would mean two regions share one measurement ---
    if len(set(col_map.values())) != 82:
        print(f"  [STOP] Only {len(set(col_map.values()))} distinct ST columns for 82 "
              f"regions — a code is being reused.")
        return
    print(f"  [OK] All 82 regions mapped to 82 distinct ST columns")

    # ---------------------------------------------------------------- restrict + qc
    print(f"\n[FSVER RESTRICTION] keeping {FSVER_KEEP} only")
    before = len(fsx_all)
    fsx = fsx_all[fsx_all[FSVER_COL] == FSVER_KEEP].copy()
    print(f"  Rows: {before} -> {len(fsx)} (dropped {before - len(fsx)})")
    print(f"  Subjects: {fsx_all[SUBJECT_COL].nunique()} -> {fsx[SUBJECT_COL].nunique()}")

    fsx, n_qc_dropped = report_qc_status(fsx_all, fsx)

    # ---------------------------------------------------------------- dates + covariates
    print(f"\n[STEP 4 setup] Dates and covariates")
    fsx["_date"] = pd.to_datetime(fsx[DATE_COL], errors="coerce")
    demo["_date"] = pd.to_datetime(demo[DATE_COL], errors="coerce")
    demo["_age"] = pd.to_numeric(demo[AGE_COL], errors="coerce")

    n_bad_date = int(fsx["_date"].isna().sum())
    if n_bad_date:
        print(f"  WARNING: {n_bad_date} scan rows have no parseable {DATE_COL} — "
              f"they cannot be diagnosis-matched.")

    # --- Collapse same-visit rescans to one row per (subject, date) ---
    print(f"  {FIELD_STRENGTH_COL} counts: "
          f"{dict(fsx[FIELD_STRENGTH_COL].value_counts(dropna=False).items())}")
    n_span_field = int((fsx.groupby(SUBJECT_COL)[FIELD_STRENGTH_COL].nunique() > 1).sum())
    print(f"  Subjects scanned at more than one field strength: {n_span_field} "
          f"(adjusted for, not dropped — see FIELD_STRENGTH_COL)")

    fsx, n_dup = deduplicate_scans(fsx)
    print(f"  Same-visit duplicate rows removed (3T preferred, then lowest "
          f"{IMAGE_ID_COL}): {n_dup}")
    print(f"  Scans remaining: {len(fsx)}")

    cov = build_subject_covariates(demo)
    fsx = attach_covariates(fsx, cov)
    if icv:
        fsx["_icv"] = pd.to_numeric(fsx[ADNI_ICV_COLUMN], errors="coerce")
    n_age = int(fsx["_age_at_scan"].notna().sum())
    n_sex = int(fsx["_sex01"].notna().sum())
    n_field = int(fsx["_field3t"].notna().sum())
    print(f"  Scans with a reconstructed age:   {n_age} / {len(fsx)} "
          f"({100.0 * n_age / len(fsx):.1f}%)")
    print(f"  Scans with a sex indicator:       {n_sex} / {len(fsx)} "
          f"({100.0 * n_sex / len(fsx):.1f}%)")
    print(f"  Scans with a field-strength code: {n_field} / {len(fsx)} "
          f"({100.0 * n_field / len(fsx):.1f}%)")

    # ---------------------------------------------------------------- step 6
    print(f"\n[STEP 6] Diagnosis-to-scan join (real dates on both sides)")
    print(f"  Matching each scan to the nearest clinical visit for that subject,")
    print(f"  with AD forward-filled only to LATER scans that matched nothing:")
    for w in WINDOW_DAYS_COMPARISON:
        _, ad_w, dir_w, fwd_w = match_diagnosis_to_scans(fsx, demo, w)
        report_window_counts(fsx, w, ad_w, dir_w, fwd_w)

    print(f"\n  Using window = +/-{WINDOW_DAYS} days for the actual output.")
    control_mask, ad_mask, ad_direct_mask, ad_forward_mask = match_diagnosis_to_scans(
        fsx, demo, WINDOW_DAYS
    )
    print(f"  Controls (dx == {CONTROL_LABEL}): {int(control_mask.sum())} scans, "
          f"{fsx.loc[control_mask, SUBJECT_COL].nunique()} subjects")
    print(f"  AD (dx == {AD_LABEL}): {int(ad_mask.sum())} scans "
          f"(direct: {int(ad_direct_mask.sum())}, "
          f"forward-filled: {int(ad_forward_mask.sum())})")
    print(f"  Excluded from both groups: dx == {MCI_LABEL} (MCI) and dx in "
          f"{EXCLUDED_LABELS} (unidentified)")

    # --- Stop rather than score against an inadequate reference group ---
    if int(control_mask.sum()) < 10:
        print(f"  [STOP] Too few controls to fit a reliable adjusted w-score.")
        return
    if int(ad_mask.sum()) < 4:
        print(f"  [STOP] Too few AD scans — check the diagnosis coding.")
        return

    # ---------------------------------------------------------------- step 4
    print(f"\n[STEP 4] Age/sex-adjusted w-scores "
          f"(fit on {int(control_mask.sum())} control scans)")
    wscores = compute_wscores_adjusted(fsx, col_map, control_mask, icv=icv)

    n_nan = int(wscores.isnull().sum().sum())
    if n_nan:
        print(f"  {n_nan} NaN w-score cells (missing FreeSurfer values or covariates) "
              f"— affected rows are dropped below.")

    # ---------------------------------------------------------------- assemble
    print(f"\nBuilding longitudinal AD output ...")
    ad_df = fsx[ad_mask].copy()
    ad_w = wscores[ad_mask].copy()

    # --- Time is measured from each subject's own first retained scan ---
    first_scan = fsx.groupby(SUBJECT_COL)["_date"].min()
    ad_df["time_years"] = (
        ad_df["_date"] - ad_df[SUBJECT_COL].map(first_scan)
    ).dt.days / 365.25

    # --- Prefix the study ID so ADNI and OASIS IDs can never silently collide ---
    ad_df["patient_id"] = "ADNI" + ad_df[SUBJECT_COL].astype(int).astype(str)
    ad_df["_match_type"] = np.where(
        ad_direct_mask.loc[ad_df.index], "direct", "forward_fill"
    )

    # --- Assemble the columns in the order pipeline.py expects ---
    out_df = pd.DataFrame()
    out_df["patient_id"] = ad_df["patient_id"].values
    out_df["time_years"] = ad_df["time_years"].values
    out_df["_match_type"] = ad_df["_match_type"].values
    for region in REGION_ORDER:
        out_df[region] = ad_w[region].values

    # --- Drop any scan missing a w-score in any region ---
    before = len(out_df)
    out_df = out_df.dropna()
    if before != len(out_df):
        print(f"  Dropped {before - len(out_df)} scans with an incomplete w-score row")

    # --- Backstop: deduplicate_scans should already guarantee this ---
    before = len(out_df)
    out_df = out_df.drop_duplicates(subset=["patient_id", "time_years"], keep="first")
    if before != len(out_df):
        print(f"  [FLAG] {before - len(out_df)} duplicate (patient_id, time_years) rows "
              f"survived deduplicate_scans — investigate, this should be 0")

    out_df = out_df.sort_values(["patient_id", "time_years"]).reset_index(drop=True)

    # ---------------------------------------------------------------- diagnostics
    counts = out_df["patient_id"].value_counts()
    print(f"\n[DIAGNOSTICS] (window = +/-{WINDOW_DAYS} days, after dropping incomplete rows)")
    print(f"  AD patients with >=1 scan: {len(counts)}")
    print(f"  AD patients with 2+ scans: {int((counts >= 2).sum())}")
    print(f"  AD scans: direct = {int((out_df['_match_type'] == 'direct').sum())}, "
          f"forward-filled = {int((out_df['_match_type'] == 'forward_fill').sum())}")
    print(f"  Timepoints per patient: min={counts.min()}, max={counts.max()}, "
          f"mean={counts.mean():.1f}")
    print(f"  Time range (years): {out_df['time_years'].min():.1f} — "
          f"{out_df['time_years'].max():.1f}")
    print(f"  W-score range: {out_df[REGION_ORDER].values.min():.3f} — "
          f"{out_df[REGION_ORDER].values.max():.3f}")

    # --- An AD cohort should sit mostly below the healthy-ageing surface ---
    vals = out_df[REGION_ORDER].values
    n_neg = int((vals < 0).sum())
    print(f"  Region-timepoints with negative w-score (MORE atrophy than controls): "
          f"{n_neg} / {vals.size} ({100.0 * n_neg / vals.size:.1f}%)")
    if n_neg < 0.5 * vals.size:
        print(f"  [FLAG] Fewer than half are negative — unexpected for an AD cohort.")

    # ---------------------------------------------------------------- step 5
    print(f"\n[STEP 5] Burden scale (imported Z_CAP={Z_CAP} and atrophy_score_normalize "
          f"from prep_oasis)")
    print(f"  PREVIEW ONLY — the saved CSV holds RAW w-scores. pipeline.py applies")
    print(f"  this transform on load, so applying it here too would double-apply it.")
    report_atrophy_score_transform(vals, label="ADNI AD output rows")

    # ---------------------------------------------------------------- step 7
    report_funnel(fsx, ad_mask, ad_direct_mask, ad_forward_mask, out_df)

    # ---------------------------------------------------------------- save
    out_df = out_df.drop(columns=["_match_type"])
    REAL_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # --- Never touch the OASIS-3 output ---
    if OUT_CSV.name == "Ad_atrophy_real.csv":
        print(f"  [STOP] Refusing to write to the OASIS-3 output filename.")
        return

    out_df.to_csv(OUT_CSV, index=False)
    print(f"\n[SAVED] {OUT_CSV}")
    print(f"  {out_df.shape[0]} rows x {out_df.shape[1]} columns")
    print(f"  Column order matches REGION_ORDER: "
          f"{list(out_df.columns[2:]) == REGION_ORDER}")
    print(f"  OASIS-3's Ad_atrophy_real.csv is untouched — these cohorts are NOT")
    print(f"  harmonised and must not be concatenated.")
    manifest_inputs = [p for p in (FSX_CSV, DEMO_CSV, DATADIC_CSV) if Path(p).exists()]
    covariates = ["age_at_scan", "sex", "field_strength"] + (["icv"] if icv else [])
    print(f"  [MANIFEST] {write_manifest(OUT_CSV, 'prep_adni.py', {'covariates': covariates, 'icv': icv, 'stage_matched': False}, manifest_inputs)}")

    # ---------------------------------------------------------------- stage-matched
    # Runs after the main output is safely written, so a failure here can never
    # leave the verified cohort half-built.
    if build_stage_matched:
        print("\n" + "=" * 66)
        print("STAGE-MATCHED COHORT (opt-in) — PPMI-comparable disease stage")
        print("=" * 66)
        report_stage_distribution(fsx, demo, ad_mask)
        early_df = build_stage_matched_cohort(fsx, demo, wscores, ad_mask, STAGE_WINDOW_YEARS)
        if early_df is not None:
            print(f"  [MANIFEST] {write_manifest(OUT_CSV_EARLY, 'prep_adni.py', {'covariates': covariates, 'icv': icv, 'stage_matched': True}, manifest_inputs + [AMY_CSV])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--stage-matched", action="store_true",
        help=f"additionally write {OUT_CSV_EARLY.name} (MCI + AD within "
             f"STAGE_WINDOW_YEARS={STAGE_WINDOW_YEARS}yr of first diagnosis). "
             f"Off by default; {OUT_CSV.name} is unaffected either way.")
    parser.add_argument(
        "--icv", action="store_true",
        help="add a head-size covariate (ADNI_ICV_COLUMN) to the w-score adjustment. Off by default.")
    args = parser.parse_args()
    main(build_stage_matched=args.stage_matched, icv=args.icv)
