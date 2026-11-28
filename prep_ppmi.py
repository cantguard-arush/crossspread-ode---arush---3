"""Convert raw PPMI FreeSurfer 7 measurements into the model-ready CSV that
pipeline.py consumes, as a SEPARATE cohort from OASIS-3 and ADNI.

1. THERE IS NO SCAN DATE. 
2. THERE IS NO FIELD-STRENGTH OR SCANNER COLUMN.
3. THE COVARIATE IS AGE AT SCAN, AS IN ADNI.
4. DIAGNOSIS COMES FROM THREE FILES THAT ARE RECONCILED, NOT PICKED BETWEEN.
5. THE PD LABEL VALUE IS INFERRED FROM THE DATA, NOT CONFIGURED

Output holds RAW (unflipped, unscaled) w-scores in the same column layout as
ADNI's Ad_atrophy_ADNI.csv: patient_id, time_years, then the 82 regions in
REGION_ORDER. pipeline.py applies atrophy_score_normalize on load, so the burden
transform is applied exactly once, downstream. Saving pre-transformed values here
would make pipeline.py apply it a second time and silently corrupt the burden
scale; this script therefore applies the transform as a REPORTED PREVIEW only.

PPMI, ADNI and OASIS-3 are NOT merged. Different scanners, sites and acquisition
protocols, with no cross-cohort harmonisation performed. This script never reads or
writes either of the other cohorts' outputs, and refuses to write to their names.

    python prep_ppmi.py --input-dir <dir>              (writes Pd_atrophy_PPMI.csv)
    python prep_ppmi.py --input-dir <dir> --out-dir <dir>
    python prep_ppmi.py --input-dir <dir> --ground-truth <ground_truth_params.json>
    python prep_ppmi.py --self-test                    (synthetic end-to-end check)

--ground-truth is optional and cross-checks the 82-region order against the
project's canonical list. Without it the order is still checked against
prep_oasis.REGION_ORDER, and the run says out loud that the canonical check was
skipped rather than implying it passed.

--self-test needs no real data at all: it generates a synthetic cohort whose CSV
headers are taken from PPMI_COLUMNS, runs the whole pipeline against it in a
temporary directory, and asserts the output schema. It keeps working after
PPMI_COLUMNS is filled in with real names, so it is the fastest way to confirm an
edit to that block did not break the wiring.

No input path is hardcoded anywhere in this file. Set --input-dir, or the
PPMI_DATA_DIR environment variable, or PPMI_INPUT_DIR below.

Runs entirely locally under the PPMI Data Use Agreement. Every print in this file
is a column name, a count, an aggregate statistic, or a diagnosis code value. No
raw row, no subject identifier and no individual patient measurement is ever
printed, including on failure paths -- terminal output gets pasted into other
tools. Patient-level values are written only to the output CSV.
"""

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# REGION_ORDER, Z_CAP, the burden transform and the ID-shape reporter are imported,
# never redefined. One definition of each governs the whole project; a local copy
# could drift from prep_oasis.py's and from ground_truth_params.json.
from prep_oasis import (
    DK_CORTICAL,
    REGION_ORDER,
    SUBCORTICAL,
    Z_CAP,
    atrophy_score_normalize,
    id_format_sample,
    report_atrophy_score_transform,
    write_manifest,
)

# ============================================================
# REAL PPMI COLUMN NAMES GO HERE. This is the ONLY block that should ever be edited
# with real values, and this file should never be shown to or processed by any AI tool
# after that edit is made.
# ============================================================
PPMI_COLUMNS = {
    "patno": "REPLACE_PATNO_COL",
    "event_id": "REPLACE_EVENT_ID_COL",
    "age_at_visit": "REPLACE_AGE_AT_VISIT_COL",
    "sex": "REPLACE_SEX_COL",
    "clinical_diag_label": "REPLACE_NEWDIAG_COL",        # Clinical_Diagnosis file
    "primary_diag_label": "REPLACE_PRIMDIAG_COL",        # Primary_Research_Diagnosis file
    "pd_history_marker_col": "REPLACE_PDDXDT_COL",       # any non-null column in
                                                           # PD_Diagnosis_History = membership signal
    "updrs_state": "REPLACE_PDSTATE_COL",                # ON/OFF marker
    "updrs_nhy": "REPLACE_NHY_COL",
    "cohort_col": "REPLACE_COHORT_COL",                  # Participant_Status file, once downloaded
    "hc_cohort_value": "REPLACE_HC_VALUE",               # whatever value means "healthy control"
    "icv": "REPLACE_ICV_COL",                            # optional head-size column, used only with --icv
}
# ============================================================
# END OF THE EDITABLE BLOCK. Nothing below this line contains a PPMI column name;
# every column reference goes through PPMI_COLUMNS[...] by key.
# ============================================================

# Marker for an unfilled entry above. A real run stops if any entry it needs still
# starts with this; --self-test does not, because it writes its synthetic headers
# FROM PPMI_COLUMNS and therefore works with the placeholders left in place.
PLACEHOLDER_PREFIX = "REPLACE_"

# Input directory. Deliberately empty: no real path is hardcoded in this file.
# Set it by --input-dir, by the PPMI_DATA_DIR environment variable, or here.
PPMI_INPUT_DIR = os.environ.get("PPMI_DATA_DIR", "")

# Output filename. PD, not AD: this is a Parkinson's cohort and pipeline.py loads
# the two under different names. The guard in save_output refuses to write to any
# of the other cohorts' filenames.
OUT_CSV_NAME = "Pd_atrophy_PPMI.csv"
HC_CSV_NAME = "Hc_atrophy_PPMI.csv"
PROTECTED_OUTPUT_NAMES = {
    "Ad_atrophy_real.csv", "Pd_atrophy_real.csv",
    "Ad_atrophy_ADNI.csv", "Ad_atrophy_ADNI_early.csv",
    "Ad_atrophy_longitudinal.csv", "Pd_atrophy_longitudinal.csv",
}

# Optional cross-check against the project's canonical region order. None means the
# check is skipped and said so out loud; pass --ground-truth <path> to run it. It is
# not defaulted to a real path for the same reason PPMI_INPUT_DIR is not.
GROUND_TRUTH_JSON = None

# Minimum control scans before an adjusted w-score is worth computing. Mirrors
# prep_oasis's and prep_adni's floor of 10; below that the control mean and residual
# SD are too unstable for the score to mean anything.
MIN_CONTROL_SCANS = 10
MIN_PATIENT_SCANS = 4

# A scan whose diagnosis had to be borrowed from a visit this many positions away in
# the reconstructed visit sequence is reported separately. There is no date to build
# a window from (see docstring point 1), so this is a REPORTING threshold, not a
# filter -- nothing is dropped on it. It exists so that a cohort whose labels came
# mostly from distant visits cannot pass unnoticed.
EVENT_DISTANCE_FLAG = 2

# Decision rule for infer_pd_label_values. A label value counts as meaning "PD" when
# at least PD_LABEL_PRECISION_MIN of the visits carrying it belong to subjects the
# diagnosis-history file lists AND it covers at least PD_LABEL_VALUE_RECALL_MIN of
# those subjects' labelled visits on its own; the accepted values together must then
# cover at least PD_LABEL_RECALL_MIN of them.
#
# The per-value recall floor is what stops a rare code that happens to appear only on
# PD subjects -- a prodromal or subtype label, say -- from scoring precision 1.0 on a
# handful of visits and being read as "Parkinson's". Precision alone cannot tell those
# apart from the real thing. All three are deliberately strict: the alternative to
# stopping here is guessing which code means Parkinson's, and a wrong guess builds a
# full-looking cohort of the wrong patients without ever raising an error.
PD_LABEL_PRECISION_MIN = 0.80
PD_LABEL_VALUE_RECALL_MIN = 0.20
PD_LABEL_RECALL_MIN = 0.80

# Medication-state tokens for the ON/OFF marker. These are the generic clinical
# terms that marker records, not PPMI-specific names; matching is case-insensitive
# and whitespace-stripped. If neither token appears, select_nhy_offstate reports the
# observed values and skips the OFF preference rather than guessing which is which.
UPDRS_STATE_OFF = "OFF"
UPDRS_STATE_ON = "ON"


# ---------------------------------------------------------------------------
# Step 2 -- region mapping. Pattern-based, from the public FreeSurfer convention.
# ---------------------------------------------------------------------------
# aparc cortical thickness columns are "<lh|rh>_<region>_thickness" and aseg
# subcortical volume columns are "<Left|Right>_<Region>_volume". That naming is a
# FreeSurfer convention, published and stable across versions, not a PPMI-specific
# schema -- which is why this step needs no entry in PPMI_COLUMNS. Separators vary
# between exports ("Left-Thalamus-Proper", "Left_Thalamus_Proper"), so the hemisphere
# prefix is matched against both and everything after it is normalised to
# lowercase-alphanumeric before comparison.
HEMI_PREFIXES = [
    ("lh_", "L"), ("lh-", "L"), ("rh_", "R"), ("rh-", "R"),
    ("left_", "L"), ("left-", "L"), ("right_", "R"), ("right-", "R"),
]

# Longest first, so "_thickness" is stripped before a bare "thickness" can match.
MEASURE_SUFFIXES = [
    ("_thickness", "thickness"), ("-thickness", "thickness"), ("thickness", "thickness"),
    ("_thickavg", "thickness"), ("_thick", "thickness"),
    ("_volume", "volume"), ("-volume", "volume"), ("volume", "volume"),
    ("_vol", "volume"),
]

# Same category as prep_oasis's SUBCORTICAL_NAME_OVERRIDE: names that no
# capitalisation or separator rule maps onto our canonical spelling. FreeSurfer calls
# the thalamus "Thalamus-Proper" (and "Thalamus" in 7.2+) and the accumbens
# "Accumbens-area"; the banks of the superior temporal sulcus is spelled out in full
# by some exports. Keys are already normalised to lowercase-alphanumeric.
REGION_NAME_OVERRIDE = {
    "thalamusproper": "thalamus",
    "thalamusprop": "thalamus",
    "accumbensarea": "accumbens",
    "banksstsuperiortemporalsulcus": "bankssts",
    "banksofsuperiortemporalsulcus": "bankssts",
    "transversetemporalgyrus": "transversetemporal",
}

# Hemisphere-tagged FreeSurfer structures that are legitimately OUTSIDE the 82-region
# DK+aseg parcellation this project models: ventricles, white matter, cerebellum,
# vessels, plexus and the aparc catch-alls. They are named here so that they can be
# skipped EXPLICITLY. Anything hemisphere-tagged that is neither one of our 82 nor on
# this list stops the run -- a column that looks like a region but matches nothing is
# either a naming variant that would silently cost us a region or a structure someone
# needs to decide about, and neither may be dropped quietly.
NON_DK_STRUCTURES = {
    "lateralventricle", "inflatvent", "inferiorlateralventricle",
    "cerebellumwhitematter", "cerebellumcortex", "cerebellum",
    "cerebralwhitematter", "cerebralcortex",
    "ventraldc", "vessel", "choroidplexus",
    "wmhypointensities", "nonwmhypointensities",
    "unknown", "corpuscallosum", "unsegmentedwhitematter",
    "meanthickness", "whitesurfacearea", "totalsurfacearea", "surfacearea",
    "numvert", "surfaceholes", "unknownthickness",
}


# Normalise region names to a comparable lowercase/alphanumeric form.
def _norm(s):
    """Lowercase a name and strip every non-alphanumeric character.

    Collapses the separator and capitalisation differences between exports, so
    "Left-Thalamus-Proper", "Left_Thalamus_Proper" and "leftthalamusproper" all
    reduce to the same key. Same helper, same reason, as prep_adni._norm.
    """
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


# Parse a FreeSurfer column name into a usable region descriptor.
def rename_region(col):
    """Parse one FreeSurfer column name into (hemisphere, canonical base, measure).

    Returns None when the column carries no hemisphere prefix at all -- an
    identifier, a visit code, a global measure -- which is a normal, non-region
    column and not an error.

    Mirrors prep_oasis.build_column_map's approach in reverse: instead of building
    candidate spellings for each of our 82 names and looking them up, it strips the
    hemisphere prefix and the measure suffix off whatever the file actually has,
    normalises the remainder, and applies REGION_NAME_OVERRIDE. Pattern-first is the
    right direction here because it also SEES the columns that map to nothing, which
    a candidate-lookup cannot, and those are exactly the ones that must stop the run
    rather than vanish.

    measure is "thickness", "volume" or None, and is used to break the tie when two
    columns normalise to the same region: a cortical region takes the thickness
    column, a subcortical one takes the volume column.
    """
    low = str(col).strip().lower()

    # --- The hemisphere prefix is what marks a column as a region measurement ---
    hemi = None
    body = None
    for prefix, h in HEMI_PREFIXES:
        if low.startswith(prefix):
            hemi, body = h, low[len(prefix):]
            break
    if hemi is None:
        return None

    # --- Strip the measure suffix, remembering which one it was ---
    measure = None
    for suffix, kind in MEASURE_SUFFIXES:
        if body.endswith(suffix) and len(body) > len(suffix):
            body, measure = body[: -len(suffix)], kind
            break

    key = _norm(body)
    key = REGION_NAME_OVERRIDE.get(key, key)
    return hemi, key, measure


# Map each canonical region to the corresponding FreeSurfer column in this export.
def build_column_map(df_columns):
    """Map each of our 82 region names to its FreeSurfer column in this file.

    Returns (col_map, missing, unrecognised, ignored, n_non_region).

    missing        -- our regions that no column matched; main() stops on these.
    unrecognised   -- hemisphere-tagged columns matching neither our 82 nor
                      NON_DK_STRUCTURES; main() stops on these too.
    ignored        -- hemisphere-tagged columns deliberately skipped, by name.
    n_non_region   -- columns with no hemisphere prefix, counted only.

    Both failure lists are returned rather than swallowed. A missing region is a hole
    in the network the model integrates over; an unrecognised one is either that same
    hole wearing a different spelling, or a structure that needs a human decision.
    """
    want = set(REGION_ORDER)
    cortical = set(DK_CORTICAL)
    subcortical = set(SUBCORTICAL)

    candidates = {}          # region -> list of (column, measure)
    unrecognised = []
    ignored = []
    n_non_region = 0

    for col in df_columns:
        parsed = rename_region(col)
        if parsed is None:
            n_non_region += 1
            continue

        hemi, key, measure = parsed
        target = f"{hemi}_{key}"

        # --- One of the 82: remember it as a candidate for that region ---
        if target in want:
            candidates.setdefault(target, []).append((col, measure))
        # --- A FreeSurfer structure we deliberately do not model ---
        elif key in NON_DK_STRUCTURES:
            ignored.append(col)
        # --- Region-shaped and unaccounted for: never dropped silently ---
        else:
            unrecognised.append((col, target))

    # --- Resolve each region, preferring the measure its modality implies ---
    col_map = {}
    missing = []
    for region in REGION_ORDER:
        options = candidates.get(region, [])
        if not options:
            missing.append(region)
            continue

        base = region.split("_", 1)[1]
        expected = "thickness" if base in cortical else "volume" if base in subcortical else None
        preferred = [c for c, m in options if m == expected]
        if preferred:
            col_map[region] = preferred[0]
        else:
            col_map[region] = options[0][0]

    return col_map, missing, unrecognised, ignored, n_non_region


# ---------------------------------------------------------------------------
# Input discovery
# ---------------------------------------------------------------------------
# Files are located by the columns they carry, not by their filenames. PPMI ships
# every table with a download-date suffix that changes on every re-export, so a
# filename pattern would break on the next download while the column signature will
# not. It also means the roles below are defined by the same PPMI_COLUMNS keys the
# rest of the script uses, so there is exactly one place to edit.
FILE_ROLE_SIGNATURE = {
    "clinical_diag": "clinical_diag_label",
    "primary_diag": "primary_diag_label",
    "pd_history": "pd_history_marker_col",
    "participant_status": "cohort_col",
    "updrs": "updrs_nhy",
}
REQUIRED_ROLES = ["imaging", "clinical_diag", "primary_diag", "pd_history", "participant_status"]
OPTIONAL_ROLES = ["updrs"]

# How many mappable region columns a file needs before it is taken to be the imaging
# table. Well clear of the handful a clinical table could coincidentally carry, well
# below 82 so a partial export is still found and then stopped on by build_column_map.
IMAGING_REGION_MIN = 40


# Read only the CSV header so files can be identified without loading patient rows.
def read_header(path):
    """Return the column names of a CSV without reading its rows.

    Header-only so that discovery over a directory of large PPMI exports costs one
    line per file, and so that no patient row is loaded from a file this run turns
    out not to need.
    """
    try:
        return list(pd.read_csv(path, nrows=0, low_memory=False).columns)
    except Exception as exc:
        print(f"  [WARNING] could not read a header from '{path.name}': {type(exc).__name__}")
        return []


# Discover which CSV files are the imaging, diagnosis, and status tables.
def discover_input_files(input_dir):
    """Assign each CSV in input_dir to a role by the columns it carries.

    Returns (roles, headers, problems). roles maps role -> Path; problems is a list
    of human-readable strings, empty when discovery is clean.

    A role matched by two files is a problem, not a coin toss: picking one would mean
    silently choosing which diagnosis table the cohort is built from. Filenames are
    printed in that case -- they are export names, not patient data.
    """
    paths = sorted(p for p in Path(input_dir).glob("*.csv") if p.is_file())
    headers = {p: read_header(p) for p in paths}
    roles = {}
    problems = []

    # --- The imaging table is the one carrying mappable region columns ---
    imaging_hits = []
    for p, cols in headers.items():
        n_mapped = len(build_column_map(cols)[0])
        if n_mapped >= IMAGING_REGION_MIN:
            imaging_hits.append((p, n_mapped))
    if len(imaging_hits) == 1:
        roles["imaging"] = imaging_hits[0][0]
    elif not imaging_hits:
        problems.append(
            f"no CSV carries at least {IMAGING_REGION_MIN} recognisable FreeSurfer "
            f"region columns -- the imaging table is missing from this directory")
    else:
        names = ", ".join(f"{p.name} ({n} regions)" for p, n in imaging_hits)
        problems.append(f"more than one CSV looks like the imaging table: {names}")

    # --- Every other role is identified by its one distinctive column ---
    for role, key in FILE_ROLE_SIGNATURE.items():
        col = PPMI_COLUMNS[key]
        hits = [p for p, cols in headers.items() if col in cols]
        if len(hits) == 1:
            roles[role] = hits[0]
        elif not hits:
            if role in REQUIRED_ROLES:
                problems.append(f"no CSV carries PPMI_COLUMNS['{key}'] -- the {role} table is missing")
        else:
            names = ", ".join(p.name for p in hits)
            problems.append(
                f"PPMI_COLUMNS['{key}'] appears in more than one CSV ({names}) -- "
                f"cannot tell which is the {role} table")

    return roles, headers, problems


# Pull only the needed columns from any CSVs that carry them.
def collect_from_all(headers, needed_keys):
    """Load, from every CSV that carries all of needed_keys, just those columns.

    Age and sex are not guaranteed to live in any one table -- an export may carry
    age on the imaging rows, on the status table, or on a separate demographics file
    -- so they are gathered from wherever they are rather than assumed into a role.
    Returns a concatenated frame, empty if no file qualifies.
    """
    cols = [PPMI_COLUMNS[k] for k in needed_keys]
    frames = []
    for p, header in headers.items():
        if all(c in header for c in cols):
            frames.append(pd.read_csv(p, usecols=cols, low_memory=False))
    if not frames:
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Step 4.1 -- the visit sequence, and the scan-to-diagnosis join built on it
# ---------------------------------------------------------------------------
# Return a clean boolean mask from a nullable True/False diagnosis column.
def _is(series, value):
    """Boolean mask that is True only where series holds exactly value.

    _dx_is_pd is a three-state column -- True, False, or missing where no diagnosis
    record reached that scan -- so it is held as object dtype with pd.NA. A plain
    `series == True` on such a column propagates NA into the result, and a mask
    carrying NA cannot index a frame ("Cannot mask with non-boolean array containing
    NA"). Every read of that column goes through here so the three-state column
    collapses to a clean two-state mask at exactly one place, with missing always
    meaning "not this value".
    """
    return series.map(lambda v: v is value).astype(bool)


# Extract the first number from a visit code for fallback ordering.
def _numeric_token(event_id):
    """Return the first integer embedded in a visit code, or None.

    Used only as the fallback ordering route in build_event_sequence, for codes that
    never appear alongside an age and so cannot be placed empirically.
    """
    m = re.search(r"(\d+)", str(event_id))
    return int(m.group(1)) if m else None


# Reconstruct the visit sequence from subject ages instead of hardcoding PPMI visit names.
def build_event_sequence(age_frame, all_event_ids):
    """Order the visit codes into a sequence, empirically where possible.

    Returns (rank, source, unorderable): rank maps visit code -> float position,
    source maps visit code -> "age" or "token", and unorderable lists codes that
    could be placed by neither route.

    The visit codes are NOT ordered by a hardcoded list of PPMI's own codes. Nothing
    in this script knows what PPMI calls its screening, baseline or follow-up visits,
    and inventing that list would be guessing at the study's schedule. Instead each
    code is placed by the MEDIAN WITHIN-SUBJECT AGE OFFSET of the visits carrying it
    -- how far past their own first visit subjects are when that code is recorded --
    which is the visit sequence as the data actually ran, and is exactly what a
    "nearest visit" fallback needs.

    A code that appears only in a table with no age column has no offset. Those are
    placed by interpolating their embedded visit number against the numbered codes
    that DO have offsets, and if that is impossible they are returned as unorderable
    for main() to stop on. Nothing is quietly appended to the end of the sequence:
    an unplaced code would attract the "nearest" match of every scan around it.
    """
    c_patno, c_event, c_age = (PPMI_COLUMNS[k] for k in ("patno", "event_id", "age_at_visit"))

    # --- Offset each visit from its own subject's first recorded age ---
    d = age_frame.dropna(subset=[c_patno, c_event, c_age]).copy()
    rank, source = {}, {}
    if len(d):
        d["_offset"] = d[c_age] - d.groupby(c_patno)[c_age].transform("min")
        med = d.groupby(c_event)["_offset"].median().sort_values()
        for i, ev in enumerate(med.index):
            rank[ev] = float(i)
            source[ev] = "age"

    # --- Place age-less codes by their visit number against the ordered ones ---
    missing = [ev for ev in all_event_ids if ev not in rank]
    unorderable = []
    if missing:
        known = sorted(
            ((_numeric_token(ev), r) for ev, r in rank.items() if _numeric_token(ev) is not None),
            key=lambda t: t[0],
        )
        xs = [t for t, _ in known]
        ys = [r for _, r in known]
        for ev in missing:
            tok = _numeric_token(ev)
            if tok is None or not xs:
                unorderable.append(ev)
            else:
                rank[ev] = float(np.interp(tok, xs, ys))
                source[ev] = "token"

    return rank, source, unorderable


# Match each scan to a diagnosis by exact visit code or nearest visit order.
def match_diagnosis_to_scans(scans, dx, rank):
    """Attach a per-visit diagnosis to every scan, exact code first, nearest second.

    Returns a frame aligned to scans' index with columns _dx_is_pd (nullable bool),
    _dx_route ("exact" / "nearest" / "none") and _dx_distance (positions moved in the
    visit sequence, 0 for an exact match, NaN when nothing matched).

    Exact first because a diagnosis recorded at the same visit code as the scan is
    the same clinic visit, and no proximity rule can improve on that. The fallback is
    the nearest code in the sequence built above, with no window: prep_adni bounds
    its fallback by +/-365 days, but PPMI's FS7 tables carry no scan date to measure
    a window against (see the module docstring), and inventing a proxy window out of
    visit positions would be a made-up number dressed as a tolerance. The distance
    actually used is recorded instead and reported per row, so the reader sees how
    far the labels travelled rather than being told they fell inside a bound.

    Ties break toward the EARLIER visit. A tie means one diagnosis before the scan
    and one after it, equidistant; taking the later one would import a diagnosis the
    subject did not yet carry at the time of the scan, which is the same
    backwards-labelling that the forward-fill in forward_fill_pd exists to prevent.
    """
    c_patno, c_event = PPMI_COLUMNS["patno"], PPMI_COLUMNS["event_id"]

    # --- Index the usable diagnosis records by subject ---
    usable = dx.dropna(subset=["_dx_is_pd"]).copy()
    usable["_rank"] = usable[c_event].map(rank)
    usable = usable.dropna(subset=["_rank"])
    by_subject = {p: g for p, g in usable.groupby(c_patno)}

    out = pd.DataFrame(
        {"_dx_is_pd": pd.Series([pd.NA] * len(scans), index=scans.index, dtype="object"),
         "_dx_route": "none",
         "_dx_distance": np.nan},
        index=scans.index,
    )

    scan_rank = scans[c_event].map(rank)
    for idx, patno, s_rank in zip(scans.index, scans[c_patno], scan_rank):
        g = by_subject.get(patno)
        if g is None or not np.isfinite(s_rank):
            continue

        # --- Exact visit-code match wins outright ---
        exact = g[g["_rank"] == s_rank]
        if len(exact):
            out.at[idx, "_dx_is_pd"] = bool(exact["_dx_is_pd"].iloc[0])
            out.at[idx, "_dx_route"] = "exact"
            out.at[idx, "_dx_distance"] = 0.0
            continue

        # --- Otherwise the nearest visit in the sequence, earlier on a tie ---
        d = (g["_rank"] - s_rank).abs()
        best = d.min()
        near = g.loc[d[d == best].index].sort_values("_rank")
        out.at[idx, "_dx_is_pd"] = bool(near["_dx_is_pd"].iloc[0])
        out.at[idx, "_dx_route"] = "nearest"
        out.at[idx, "_dx_distance"] = float(best)

    return out


# Forward-fill PD labels to later visits once disease is established.
def forward_fill_pd(scans, matched, rank, dx):
    """Forward-fill the PD label to a subject's later scans once it is established.

    Returns (forward_mask, n_reversal). forward_mask covers scans that did NOT get a
    PD label from the exact/nearest join but sit at or after that subject's first
    PD-labelled visit; n_reversal counts the scans deliberately left alone.

    Same progressive-disease logic as prep_oasis's AD forward-fill: Parkinson's does
    not reverse, so once a subject has a PD-labelled visit, their later scans are PD
    whatever the nearest available record happens to say. Propagation is strictly
    forward -- an earlier scan is never relabelled by a later diagnosis, because at
    that visit the subject may genuinely not yet have met the criteria.

    It is narrower than prep_oasis's in one respect. prep_oasis forward-fills over
    every non-direct row; here a scan whose visit code EXACTLY matches a not-PD
    record is left as not-PD, because a label recorded at the very same visit is the
    strongest evidence there is about that visit and a preprocessing script should
    not overrule it. Those scans are counted as n_reversal and reported instead:
    a not-PD record after a confirmed PD one is a real inconsistency in the source
    data, and it should surface as a number a reader can act on rather than be
    quietly papered over in either direction.

    The fallback in match_diagnosis_to_scans is unbounded, so a scan almost always
    receives some label and prep_adni's "matched nothing at all" condition would make
    this function dead code. The condition that matters here is different: the
    nearest record can be an EARLIER not-PD visit (a tie breaks toward the earlier
    one) or a later stray, and this is what corrects those.
    """
    c_patno, c_event = PPMI_COLUMNS["patno"], PPMI_COLUMNS["event_id"]

    # --- Each subject's earliest PD-labelled visit, as a sequence position ---
    pd_rows = dx[_is(dx["_dx_is_pd"], True)].copy()
    pd_rows["_rank"] = pd_rows[c_event].map(rank)
    first_pd = pd_rows.dropna(subset=["_rank"]).groupby(c_patno)["_rank"].min()

    subj_first = scans[c_patno].map(first_pd)
    scan_rank = scans[c_event].map(rank)

    after_first_pd = (
        subj_first.notna() & scan_rank.notna() & (scan_rank >= subj_first)
    ).fillna(False)
    already_pd = _is(matched["_dx_is_pd"], True).values
    exact_not_pd = (
        matched["_dx_route"].eq("exact") & _is(matched["_dx_is_pd"], False)
    ).values

    forward_mask = after_first_pd & ~already_pd & ~exact_not_pd
    n_reversal = int((after_first_pd & exact_not_pd).sum())
    return forward_mask, n_reversal


# ---------------------------------------------------------------------------
# Step 4.2 -- diagnosis reconciliation across the three diagnosis sources
# ---------------------------------------------------------------------------
# Infer which diagnosis values actually mean Parkinson's disease.
def infer_pd_label_values(dx_long, member_patnos, label_key):
    """Work out which values of one diagnosis label column mean "Parkinson's".

    Returns (pd_values, table). table is a list of one dict per distinct label value
    holding its member/non-member visit counts, precision and recall; the caller
    prints it whether or not the inference succeeds, because it is the evidence for
    the decision either way. It is a plain list rather than a frame so that printing
    it can never become a row dump of anything else. pd_values is empty when the
    inference is not decisive, and the caller stops on that.

    This is inferred rather than configured because PPMI_COLUMNS carries column
    NAMES, and the code that means Parkinson's inside those columns is a different
    kind of fact that the block does not hold. The alternative to inferring it is
    hardcoding a guess at PPMI's diagnosis coding, which would be wrong silently:
    a mis-guessed code produces a full-looking cohort of the wrong patients.

    The anchor is the diagnosis-history file. Its presence for a subject is the
    membership signal (the file has no label field of its own), so a label value that
    turns up almost exclusively on those subjects' visits is the PD value. Both
    thresholds must hold: precision, so a value common to everyone cannot qualify;
    and combined recall, so a rare synonym alone cannot stand in for the main code.

    Accepting several values is deliberate -- an export that spells the same
    diagnosis two ways would otherwise fail recall and stop the run for no reason.
    """
    col = PPMI_COLUMNS[label_key]
    d = dx_long.dropna(subset=[col])
    is_member = d[PPMI_COLUMNS["patno"]].isin(member_patnos)

    n_member = d[is_member][col].value_counts()
    n_other = d[~is_member][col].value_counts()
    values = sorted(set(n_member.index) | set(n_other.index), key=str)

    total_member = int(n_member.sum())
    rows = []
    for v in values:
        a = int(n_member.get(v, 0))
        b = int(n_other.get(v, 0))
        rows.append({
            "value": v,
            "visits_in_history_file": a,
            "visits_not_in_history_file": b,
            "precision": a / (a + b) if (a + b) else 0.0,
            "recall": a / total_member if total_member else 0.0,
        })
    if not total_member:
        return [], rows

    accepted = [
        r["value"] for r in rows
        if r["precision"] >= PD_LABEL_PRECISION_MIN and r["recall"] >= PD_LABEL_VALUE_RECALL_MIN
    ]
    covered = sum(r["recall"] for r in rows if r["value"] in accepted)
    if not accepted or covered < PD_LABEL_RECALL_MIN:
        return [], rows
    return accepted, rows


# Resolve the two diagnosis sources into a single agreed PD label per visit.
def reconcile_diagnoses(clinical, primary, member_patnos):
    """Merge the two label sources per visit and report where they disagree.

    Returns (dx, report). dx is one row per (subject, visit) with _dx_is_pd set only
    where the sources agree or only one of them speaks; report holds the counts and
    the 2-way agreement table for printing.

    Visits where the two labels disagree are EXCLUDED, not resolved. Preferring one
    file over the other would be a substantive claim about which instrument is right,
    made silently inside a preprocessing script; excluding them makes the cost
    visible as a count in the report and leaves the choice to whoever can make it.
    Visits where only one source has a record are kept and counted separately -- that
    is a coverage gap, not a contradiction.
    """
    c_patno, c_event = PPMI_COLUMNS["patno"], PPMI_COLUMNS["event_id"]
    c_clin, c_prim = PPMI_COLUMNS["clinical_diag_label"], PPMI_COLUMNS["primary_diag_label"]

    # --- One row per (subject, visit) on each side before merging ---
    left = clinical[[c_patno, c_event, c_clin]].drop_duplicates(subset=[c_patno, c_event])
    right = primary[[c_patno, c_event, c_prim]].drop_duplicates(subset=[c_patno, c_event])
    dx = left.merge(right, on=[c_patno, c_event], how="outer")

    # --- Infer what each source calls Parkinson's, against the history file ---
    clin_values, clin_table = infer_pd_label_values(dx, member_patnos, "clinical_diag_label")
    prim_values, prim_table = infer_pd_label_values(dx, member_patnos, "primary_diag_label")

    report = {
        "clin_values": clin_values, "clin_table": clin_table,
        "prim_values": prim_values, "prim_table": prim_table,
    }
    if not clin_values or not prim_values:
        return dx, report

    # --- Binarise each source, keeping "no record" distinct from "not PD" ---
    # Nullable "boolean" rather than object-with-NaN: a visit with no record from one
    # source must stay distinguishable from one recorded as not-PD, and the three
    # states have to survive the comparisons below without turning into False by
    # accident. Each derived mask is then collapsed to a plain bool for indexing.
    clin_pd = dx[c_clin].isin(clin_values).astype("boolean").mask(dx[c_clin].isna())
    prim_pd = dx[c_prim].isin(prim_values).astype("boolean").mask(dx[c_prim].isna())

    def _mask(expr):
        return expr.fillna(False).astype(bool)

    both = _mask(clin_pd.notna() & prim_pd.notna())
    agree = _mask(both & (clin_pd == prim_pd))
    conflict = _mask(both & (clin_pd != prim_pd))
    clin_only = _mask(clin_pd.notna() & prim_pd.isna())
    prim_only = _mask(prim_pd.notna() & clin_pd.isna())

    # --- Take the agreed label, or the only one on offer; conflicts stay unset ---
    resolved = pd.Series(pd.NA, index=dx.index, dtype="object")
    resolved[agree] = clin_pd[agree]
    resolved[clin_only] = clin_pd[clin_only]
    resolved[prim_only] = prim_pd[prim_only]
    dx["_dx_is_pd"] = resolved
    dx["_dx_conflict"] = conflict

    # --- Membership consistency against the diagnosis-history file ---
    dx["_history_member"] = dx[c_patno].isin(member_patnos)

    report.update({
        "n_visits": len(dx),
        "n_both": int(both.sum()),
        "n_agree": int(agree.sum()),
        "n_conflict": int(conflict.sum()),
        "n_clin_only": int(clin_only.sum()),
        "n_prim_only": int(prim_only.sum()),
        "n_neither": int(_mask(clin_pd.isna() & prim_pd.isna()).sum()),
        "crosstab": pd.crosstab(
            clin_pd.map({True: "PD", False: "not-PD"}).fillna("no record").rename("clinical"),
            prim_pd.map({True: "PD", False: "not-PD"}).fillna("no record").rename("primary"),
            dropna=False,
        ),
        "membership": pd.crosstab(
            resolved.map({True: "labelled PD", False: "labelled not-PD"})
                    .fillna("unresolved (conflict)").rename("visit label"),
            dx["_history_member"].map({True: "in history file", False: "not in history file"})
                                 .rename("history file"),
            dropna=False,
        ),
    })
    return dx, report


# Print the diagnosis agreement and membership checks for the human reader.
def report_reconciliation(report):
    """Print the agreement table, the membership cross-tab and the conflict count.

    Every number here is a count over visits and every label is a diagnosis code, so
    nothing subject-identifying leaves this function.
    """
    print(f"\n[STEP 4] Diagnosis reconciliation (two label sources + history membership)")

    for key, label in (("clin_table", "clinical diagnosis label"),
                       ("prim_table", "primary research diagnosis label")):
        t = report[key]
        print(f"\n  PD-value inference for the {label}:")
        if not t:
            print(f"    (no non-null values)")
            continue
        print(f"    {'value':<24} {'in-history':>11} {'not-in-hist':>12} {'precision':>10} {'recall':>8}")
        for r in t:
            print(f"    {str(r['value'])[:24]:<24} {r['visits_in_history_file']:>11} "
                  f"{r['visits_not_in_history_file']:>12} {r['precision']:>10.2f} {r['recall']:>8.2f}")

    print(f"\n  Values read as PD -- clinical: {report['clin_values']}, "
          f"primary: {report['prim_values']}")

    if "crosstab" not in report:
        return

    print(f"\n  2-way agreement (rows = clinical, columns = primary research), visits:")
    for line in report["crosstab"].to_string().splitlines():
        print(f"    {line}")

    n = max(report["n_both"], 1)
    print(f"\n  Visits with both labels:      {report['n_both']}")
    print(f"    agree:                      {report['n_agree']} ({100.0 * report['n_agree'] / n:.1f}%)")
    print(f"    DISAGREE (excluded):        {report['n_conflict']} "
          f"({100.0 * report['n_conflict'] / n:.1f}%)")
    print(f"  Visits with one label only:   clinical {report['n_clin_only']}, "
          f"primary {report['n_prim_only']} (kept, counted as single-source)")
    print(f"  Visits with neither label:    {report['n_neither']}")

    print(f"\n  Membership consistency against the diagnosis-history file:")
    for line in report["membership"].to_string().splitlines():
        print(f"    {line}")
    print(f"    (the PD value inference is anchored on this file, so this is a")
    print(f"     COVERAGE check -- which labelled visits sit outside it -- and not an")
    print(f"     independent confirmation of the inference.)")


# ---------------------------------------------------------------------------
# Step 4.3 -- the control group
# ---------------------------------------------------------------------------
# Load the healthy-control subjects from the participant-status table.
def load_control_subjects(status_path):
    """Return the set of healthy-control subjects from the participant-status table.

    Returns (control_patnos, stop_reason). stop_reason is None on success and a
    printable explanation otherwise; main() stops on it instead of continuing.

    The control group is defined ONLY by the cohort column equalling the configured
    healthy-control value. There is no fallback definition. The obvious fallback --
    "everyone the diagnosis files do not call PD" -- would sweep in prodromal
    subjects, SWEDD subjects and every unlabelled participant, and those are exactly
    the people whose brains a Parkinson's w-score must NOT be measured against: a
    reference group contaminated with early disease shifts the mean toward the
    patients and shrinks every score toward zero. Stopping costs one download.
    Guessing costs the meaning of every number downstream.
    """
    c_patno, c_cohort = PPMI_COLUMNS["patno"], PPMI_COLUMNS["cohort_col"]
    hc_value = PPMI_COLUMNS["hc_cohort_value"]

    if status_path is None or not Path(status_path).exists():
        return set(), (
            "the participant-status table is not in the input directory, so the "
            "healthy-control group cannot be defined.\n"
            "         Download it, put it in the input directory, and re-run. Do not "
            "substitute\n"
            "         'everyone not labelled PD' -- see load_control_subjects for why "
            "that reference\n"
            "         group would be contaminated with prodromal subjects.")

    status = pd.read_csv(status_path, low_memory=False)
    if c_cohort not in status.columns:
        return set(), (f"PPMI_COLUMNS['cohort_col'] is not a column of the "
                       f"participant-status table.")

    # --- Compare as trimmed strings, so a numeric 1 and a quoted '1' still meet ---
    cohort = status[c_cohort].astype(str).str.strip()
    target = str(hc_value).strip()
    hit = cohort == target

    if not hit.any():
        counts = dict(list(cohort.value_counts(dropna=False).items())[:20])
        return set(), (
            f"no participant carries the configured healthy-control cohort value.\n"
            f"         Observed values in that column (top 20, counts): {counts}\n"
            f"         Set PPMI_COLUMNS['hc_cohort_value'] to whichever of those means "
            f"healthy control.")

    return set(status.loc[hit, c_patno].dropna().unique()), None


# ---------------------------------------------------------------------------
# Step 4.4 / 4.5 -- covariates, time, and the adjusted w-score
# ---------------------------------------------------------------------------
# Add age, baseline age, time, and sex covariates to the MRI rows.
def attach_covariates(scans, age_frame, sex_frame):
    """Add age at visit, baseline age, time_years and a 0/1 sex indicator to scans.

    time_years is age at this visit minus that subject's own baseline age, so it is
    measured in the same units as the ages that produced it and needs no calendar
    date -- which is fortunate, because there is none (module docstring, point 1).
    Baseline is the subject's EARLIEST RETAINED SCAN, not their earliest recorded
    visit anywhere in the study: a clinical visit with no imaging contributes no row
    to the model, so counting time from it would put every trajectory's origin at a
    timepoint the solver never sees.

    Sex is recoded to a plain 0/1 indicator from whichever two values the column
    actually uses, lowest sorted value to 0. Which sex maps to 1 is then arbitrary
    and the coefficient's sign is not interpretable on its own -- but the ADJUSTMENT
    is identical either way, because a linear model on an indicator fits the same two
    group means whichever way round the coding runs. Refusing to hardcode a coding
    scheme matters more here than a readable coefficient sign. Three or more distinct
    values are not silently binned; the caller stops.
    """
    c_patno, c_event = PPMI_COLUMNS["patno"], PPMI_COLUMNS["event_id"]
    c_age, c_sex = PPMI_COLUMNS["age_at_visit"], PPMI_COLUMNS["sex"]

    # --- One age per (subject, visit), median if an export repeats it ---
    a = age_frame.dropna(subset=[c_patno, c_event, c_age])
    age_by_visit = a.groupby([c_patno, c_event])[c_age].median()
    keys = pd.MultiIndex.from_arrays([scans[c_patno], scans[c_event]])
    scans["_age_at_visit"] = age_by_visit.reindex(keys).values

    # --- Baseline age = the subject's earliest RETAINED scan ---
    scans["_baseline_age"] = scans.groupby(c_patno)["_age_at_visit"].transform("min")
    scans["time_years"] = scans["_age_at_visit"] - scans["_baseline_age"]

    # --- Sex: one value per subject, recoded to an indicator ---
    s = sex_frame.dropna(subset=[c_patno, c_sex])
    per_subject = s.groupby(c_patno)[c_sex].agg(lambda v: v.iloc[0])
    n_inconsistent = int((s.groupby(c_patno)[c_sex].nunique() > 1).sum())
    distinct = sorted(pd.unique(per_subject.dropna()), key=str)
    if len(distinct) > 2:
        return scans, distinct, n_inconsistent
    coding = {v: float(i) for i, v in enumerate(distinct)}
    scans["_sex01"] = scans[c_patno].map(per_subject).map(coding)
    return scans, distinct, n_inconsistent


# Compute covariate-adjusted w-scores relative to healthy controls for PPMI.
def compute_wscores_adjusted_ppmi(df, col_map, control_mask, icv=False):
    """Convert every raw measurement to an AGE-AT-SCAN- AND SEX-ADJUSTED w-score.

    THIS IS THE PPMI VARIANT. Three sibling functions now exist and they produce
    different numbers from the same input, so they are deliberately named apart and
    must never be treated as interchangeable:

      prep_oasis.compute_wscores            plain z-score, no covariates
      prep_adni.compute_wscores_adjusted    age-at-scan + sex + FIELD STRENGTH
      this one                              age-at-scan + sex, NO field strength

    Per region, the procedure mirrors prep_adni.compute_wscores_adjusted:
      1. Among CONTROLS only, fit  value ~ 1 + age_at_scan + sex  by least squares.
      2. For EVERY scan, control and patient alike, take the residual
         value - predicted(their own age at that scan and sex).
      3. Divide by the standard deviation of the CONTROL residuals.

    Fitting on controls only is what makes this a w-score rather than a residual
    z-score: the reference surface is "what a healthy person of this age and sex
    looks like", so a patient's score measures deviation from healthy ageing rather
    than from a mixed population whose own mean is dragged down by the disease being
    measured.

    NO SCANNER OR FIELD-STRENGTH TERM IS FITTED, because PPMI's FS7 tables carry no
    such column. In ADNI that offset was about one control SD and 229 subjects
    crossed it mid-trajectory; nothing here rules out an offset of similar size
    between PPMI sites, and if one exists it is still inside these w-scores. Treat
    that as an open limitation of this cohort, not as evidence of its absence.

    Age at scan, as in prep_adni, so both cohorts remove healthy aging from each
    trajectory the same way. With baseline age instead, normal aging would stay in the
    PD trajectories and the frozen AD rule could look predictive by forecasting
    ordinary aging. The age slope is fitted on controls at different ages
    (cross-sectional), so it approximates the within-person aging rate but is not the
    same thing; that is a stated limitation. Baseline age is still used for time_years.

    Sign convention is unchanged from prep_oasis: cortical thickness and subcortical
    volume both DECREASE with atrophy, so more atrophy is a more NEGATIVE w-score.
    These are raw, unflipped scores; the flip happens downstream in
    atrophy_score_normalize.

    Three guard rails warn rather than fail silently: fewer than 5 usable controls
    leaves the fit unstable, a rank-deficient design means the covariates could not
    be separated, and a near-zero residual SD would make the division explode.
    """
    result = pd.DataFrame(index=df.index, columns=REGION_ORDER, dtype=np.float64)

    # --- Build the design matrix once; it is the same for every region ---
    age = pd.to_numeric(df["_age_at_visit"], errors="coerce").values.astype(np.float64)
    sex = pd.to_numeric(df["_sex01"], errors="coerce").values.astype(np.float64)
    X = np.column_stack([np.ones_like(age), age, sex])
    n_terms = X.shape[1]
    covariates_ok = np.isfinite(age) & np.isfinite(sex)
    if icv:
        head = pd.to_numeric(df["_icv"], errors="coerce").values.astype(np.float64)
        X = np.column_stack([X, head])
        n_terms = X.shape[1]
        covariates_ok = covariates_ok & np.isfinite(head)

    ctrl_arr = np.asarray(control_mask, dtype=bool)
    n_warn = 0
    age_slopes = []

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
            print(f"  WARNING: rank-deficient design for {target_region} — age at scan "
                  f"and sex are not separable in the control set")
            n_warn += 1

        # --- Fit the healthy-ageing surface on controls only ---
        beta, *_ = np.linalg.lstsq(Xc, y[fit_rows], rcond=None)
        age_slopes.append(beta[1])

        # --- Residual for every scan, against its own age at scan and sex ---
        resid = y - X @ beta
        resid[~covariates_ok] = np.nan

        # --- Scale by the control residual spread ---
        resid_sd = float(np.std(resid[fit_rows]))
        if resid_sd < 1e-6:
            print(f"  WARNING: near-zero control residual SD for {target_region} — "
                  f"w-score undefined, filling 0")
            result[target_region] = 0.0
            n_warn += 1
        else:
            result[target_region] = resid / resid_sd

    # --- Sanity check: healthy ageing should shrink most regions ---
    if age_slopes:
        slopes = np.asarray(age_slopes, dtype=np.float64)
        n_neg = int((slopes < 0).sum())
        print(f"  Age coefficient negative (region shrinks with age, as expected) in "
              f"{n_neg} / {len(slopes)} regions")
        if n_neg < 0.5 * len(slopes):
            print(f"  [WARNING] Fewer than half the regions shrink with age — check the "
                  f"age covariate before trusting these adjustments.")

    print(f"  Regions fitted: {len(col_map)}, warnings raised: {n_warn}")
    print(f"  NO field-strength/scanner covariate was fitted — PPMI's FS7 tables carry")
    print(f"  no such column. Any site or scanner offset remains in these w-scores.")
    return result


# ---------------------------------------------------------------------------
# Step 4.6 -- Hoehn & Yahr stage, OFF-state preferred
# ---------------------------------------------------------------------------
# Pick one Hoehn & Yahr stage per visit, preferring the OFF state when present.
def select_nhy_offstate(updrs):
    """Pick one Hoehn & Yahr stage per (subject, visit), preferring the OFF state.

    Returns (nhy, report). nhy is indexed by (subject, visit) with columns _nhy and
    _nhy_source, where _nhy_source is "off", "on_fallback" or "state_missing".

    OFF is preferred because it is the comparable measurement. ON-state stage is
    recorded under whatever dopaminergic medication the subject happens to be taking
    that day, so it measures treated function rather than disease extent, and it
    moves with a dose change that nothing in these tables records. A visit with both
    keeps OFF -- never an average of the two, which would be a number describing
    neither state.

    The ON fallback is kept rather than dropped, because dropping every ON-only visit
    would thin the longitudinal cohort in a way that correlates with treatment, but
    every fallback row is flagged so the share is visible and a cohort resting mostly
    on ON-state stages cannot pass unnoticed.

    Stage is REPORTING ONLY. It never enters the output CSV, the w-scores or the
    cohort filter, so a missing or unusable state marker degrades this to a warning
    rather than stopping the run.
    """
    c_patno, c_event = PPMI_COLUMNS["patno"], PPMI_COLUMNS["event_id"]
    c_state, c_nhy = PPMI_COLUMNS["updrs_state"], PPMI_COLUMNS["updrs_nhy"]

    d = updrs.dropna(subset=[c_nhy]).copy()
    state = d[c_state].astype(str).str.strip().str.upper() if c_state in d.columns else pd.Series("", index=d.index)
    observed = dict(list(state.value_counts(dropna=False).items())[:10])

    is_off = state == UPDRS_STATE_OFF
    is_on = state == UPDRS_STATE_ON

    rows = []
    for (patno, event), g in d.groupby([c_patno, c_event]):
        off_g = g[is_off.reindex(g.index, fill_value=False)]
        on_g = g[is_on.reindex(g.index, fill_value=False)]
        if len(off_g):
            rows.append((patno, event, float(pd.to_numeric(off_g[c_nhy], errors="coerce").median()), "off"))
        elif len(on_g):
            rows.append((patno, event, float(pd.to_numeric(on_g[c_nhy], errors="coerce").median()), "on_fallback"))
        else:
            rows.append((patno, event, float(pd.to_numeric(g[c_nhy], errors="coerce").median()), "state_missing"))

    nhy = pd.DataFrame(rows, columns=[c_patno, c_event, "_nhy", "_nhy_source"])
    report = {
        "observed_states": observed,
        "has_off": bool(is_off.any()),
        "has_on": bool(is_on.any()),
        "counts": dict(nhy["_nhy_source"].value_counts().items()) if len(nhy) else {},
        "distribution": dict(nhy["_nhy"].value_counts(dropna=False).sort_index().items()) if len(nhy) else {},
    }
    return nhy, report


# Report the OFF-vs-ON stage mix used for the cohort.
def report_nhy(report, n_scans_with_stage, n_scans):
    """Print which medication state each retained stage came from, and the spread."""
    print(f"\n[STEP 8] Hoehn & Yahr stage (OFF preferred, ON used as a flagged fallback)")
    if not report:
        print(f"  [WARNING] No table in the input directory carries "
              f"PPMI_COLUMNS['updrs_nhy'] — stage reporting skipped.")
        print(f"  This does NOT affect the output CSV: stage is reporting only.")
        return

    print(f"  Observed values of the ON/OFF marker (counts): {report['observed_states']}")
    if not report["has_off"] and not report["has_on"]:
        print(f"  [WARNING] Neither '{UPDRS_STATE_OFF}' nor '{UPDRS_STATE_ON}' appears in "
              f"that marker.")
        print(f"  Every stage below is therefore unstated-state, not OFF-state — do not")
        print(f"  report these as OFF-state stages.")

    counts = report["counts"]
    total = max(sum(counts.values()), 1)
    print(f"  Visit-stages by source: OFF = {counts.get('off', 0)} "
          f"({100.0 * counts.get('off', 0) / total:.1f}%), "
          f"ON fallback = {counts.get('on_fallback', 0)} "
          f"({100.0 * counts.get('on_fallback', 0) / total:.1f}%), "
          f"state missing = {counts.get('state_missing', 0)} "
          f"({100.0 * counts.get('state_missing', 0) / total:.1f}%)")
    if counts.get("on_fallback", 0) > 0.5 * total:
        print(f"  [WARNING] More than half the stages came from the ON state — these")
        print(f"            describe treated function, not disease extent.")
    print(f"  Stage distribution across matched visits: {report['distribution']}")
    print(f"  Scans in the final cohort carrying a stage: {n_scans_with_stage} / {n_scans}")


# ---------------------------------------------------------------------------
# Step 7 -- join yield
# ---------------------------------------------------------------------------
# Summarise how many scans and subjects survived the diagnosis join.
def report_join_yield(scans, matched, forward_mask, pd_mask, out_df, distances):
    """Print the join-yield funnel: how each label was obtained and what survived.

    Mirrors prep_oasis's and prep_adni's fix-report format so the three cohorts can
    be read side by side. The final stage counts subjects surviving into the SAVED
    file after incomplete rows were dropped, and then the subjects with 2 or more
    timepoints, because that last number is the only one the model actually consumes
    -- pipeline.py drops single-timepoint patients on load, so reporting the
    one-visit count as the cohort size would overstate what was delivered.
    """
    c_patno = PPMI_COLUMNS["patno"]
    print(f"\n[STEP 10] Join yield")

    n_exact = int((matched["_dx_route"] == "exact").sum())
    n_near = int((matched["_dx_route"] == "nearest").sum())
    n_none = int((matched["_dx_route"] == "none").sum())
    n_fwd = int(forward_mask.sum())
    total = max(len(scans), 1)

    print(f"  Scan-to-diagnosis match route (all {len(scans)} retained scans):")
    print(f"    exact visit-code match:            {n_exact} ({100.0 * n_exact / total:.1f}%)")
    print(f"    nearest visit-code fallback:       {n_near} ({100.0 * n_near / total:.1f}%)")
    print(f"    no diagnosis record for that subject: {n_none} "
          f"({100.0 * n_none / total:.1f}%)")
    print(f"    ...of those, PD by forward-fill:   {n_fwd}")

    # --- How far the fallback labels actually travelled (exact matches are 0 by
    #     construction and would drag the median to zero, so they are excluded) ---
    d = distances[matched["_dx_route"] == "nearest"].dropna()
    if len(d):
        far = int((d >= EVENT_DISTANCE_FLAG).sum())
        print(f"  Fallback distance in visit positions: median={d.median():.1f}, "
              f"max={d.max():.0f}")
        print(f"    borrowed from {EVENT_DISTANCE_FLAG}+ visits away: {far} "
              f"({100.0 * far / max(len(d), 1):.1f}% of fallback matches)")
        if far > 0.5 * len(d):
            print(f"    [WARNING] Most fallback labels came from {EVENT_DISTANCE_FLAG}+ "
                  f"visits away. There is no scan date")
            print(f"              to bound this with, so judge the cohort on this number.")

    # --- Subject funnel through to the saved file ---
    n_total = scans[c_patno].nunique()
    pd_subjects = scans.loc[pd_mask, c_patno]
    n_pd_ever = pd_subjects.nunique()
    scans_per_subject = scans[c_patno].value_counts()
    ids = list(pd_subjects.unique())
    n_pd_2plus_scans = int((scans_per_subject.loc[ids] >= 2).sum()) if ids else 0

    print(f"\n  Subject funnel:")
    print(f"    1. Subjects with retained imaging:              {n_total}")
    print(f"    2. Subjects ever PD-labelled:                   {n_pd_ever} "
          f"({100.0 * n_pd_ever / max(n_total, 1):.1f}% of stage 1)")
    print(f"    3. ...of which with 2+ scans (any label):       {n_pd_2plus_scans} "
          f"({100.0 * n_pd_2plus_scans / max(n_pd_ever, 1):.1f}% of stage 2)")

    counts = out_df["patient_id"].value_counts()
    n_final_1 = int((counts >= 1).sum())
    n_final_2 = int((counts >= 2).sum())
    print(f"    4. Patients with >=1 PD scan in the saved file: {n_final_1}")
    print(f"    5. Patients with 2+ PD scans in the saved file: {n_final_2} "
          f"({100.0 * n_final_2 / max(n_final_1, 1):.1f}% retention)")
    print(f"\n  EXPECTED FINAL n (what pipeline.py will load, single-timepoint")
    print(f"  patients dropped on load): {n_final_2} patients, "
          f"{int(counts[counts >= 2].sum())} timepoints.")
    return n_final_2


# ---------------------------------------------------------------------------
# Step 3 -- synthetic test data
# ---------------------------------------------------------------------------
# Fake values, chosen to be obviously fake. Nothing here is a PPMI code: these
# strings exist so the pipeline can be exercised end to end before any real file is
# downloaded, and so that a run against synthetic data can never be mistaken for a
# run against real data in a log.
SYNTH_DX_PD = "SYNTH_DX_PD"
SYNTH_DX_NOT_PD = "SYNTH_DX_NOT_PD"
SYNTH_DX_PRODROMAL = "SYNTH_DX_PRODROMAL"
SYNTH_COHORT_PD = "SYNTH_COHORT_PD"
SYNTH_VISITS = ["SYNTH_V0", "SYNTH_V1", "SYNTH_V2", "SYNTH_V3", "SYNTH_V4"]

# Reverse of REGION_NAME_OVERRIDE, for writing synthetic headers in FreeSurfer's own
# spelling rather than ours -- the point of the synthetic file is to look like the
# real export to the mapper, quirks included.
SYNTH_FS_SUBCORTICAL_NAME = {
    "thalamus": "Thalamus_Proper",
    "accumbens": "Accumbens_area",
}

# Hemisphere-tagged structures FreeSurfer emits that are not among our 82. Included
# in the synthetic imaging file on purpose, so the run exercises the "recognised but
# deliberately not modelled" branch of build_column_map instead of only the happy path.
SYNTH_EXTRA_FS_COLUMNS = [
    "Left_Lateral_Ventricle_volume", "Right_Lateral_Ventricle_volume",
    "Left_VentralDC_volume", "Right_VentralDC_volume",
    "Left_Cerebellum_Cortex_volume", "Left_choroid_plexus_volume",
    "lh_MeanThickness_thickness", "rh_MeanThickness_thickness",
]


# Generate synthetic FreeSurfer-style region column names for self-tests.
def synthetic_region_columns():
    """Return {our region name -> the FreeSurfer column name to write for it}.

    Built from REGION_ORDER through the same public convention build_column_map
    parses: lh_/rh_ + region + _thickness for cortical, Left_/Right_ + Region +
    _volume for subcortical, with FreeSurfer's own spelling for the two subcortical
    names that have one.
    """
    out = {}
    for region in REGION_ORDER:
        hemi, base = region.split("_", 1)
        if base in set(SUBCORTICAL):
            prefix = "Left_" if hemi == "L" else "Right_"
            name = SYNTH_FS_SUBCORTICAL_NAME.get(base, base.capitalize())
            out[region] = f"{prefix}{name}_volume"
        else:
            prefix = "lh_" if hemi == "L" else "rh_"
            out[region] = f"{prefix}{base}_thickness"
    return out


# Create a synthetic PPMI-shaped dataset for end-to-end validation.
def generate_synthetic_ppmi(dest, n_subjects=25, seed=20260830):
    """Write a complete synthetic PPMI-shaped dataset into dest.

    Every CSV header is taken from PPMI_COLUMNS, so this generator keeps working
    unchanged after that block is filled in with real column names -- which is the
    point: --self-test then verifies the real names are wired through correctly
    without needing a single real patient row.

    The cohort is deliberately awkward rather than clean. It contains subjects whose
    imaging and diagnosis visits do not line up (exercising the nearest-visit
    fallback), two subjects whose labels disagree between the two diagnosis sources
    (exercising the conflict exclusion), a subject recorded as not-PD at a visit
    AFTER a confirmed PD visit (exercising the forward-fill), another recorded that
    way at an exactly-matched visit (exercising the reversal flag, which must NOT
    forward-fill), a rare third diagnosis value (which must NOT be inferred as PD),
    and FreeSurfer structures outside the 82 (which must be skipped by name, not
    silently). Values are plausible but meaningless.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    c_patno, c_event = PPMI_COLUMNS["patno"], PPMI_COLUMNS["event_id"]
    c_age, c_sex = PPMI_COLUMNS["age_at_visit"], PPMI_COLUMNS["sex"]
    c_clin, c_prim = PPMI_COLUMNS["clinical_diag_label"], PPMI_COLUMNS["primary_diag_label"]
    c_hist, c_cohort = PPMI_COLUMNS["pd_history_marker_col"], PPMI_COLUMNS["cohort_col"]
    c_state, c_nhy = PPMI_COLUMNS["updrs_state"], PPMI_COLUMNS["updrs_nhy"]

    region_cols = synthetic_region_columns()
    cortical = set(DK_CORTICAL)

    # --- Half the subjects are controls; fake IDs, nothing derived from a real one ---
    patnos = [900001 + i for i in range(n_subjects)]
    is_pd = {p: (i % 2 == 1) for i, p in enumerate(patnos)}
    baseline_age = {p: float(rng.uniform(40, 85)) for p in patnos}
    sex = {p: int(rng.integers(0, 2)) for p in patnos}

    # --- Named subjects for the awkward cases, so the tests are not luck ---
    pd_ids = [p for p in patnos if is_pd[p]]
    subj_forward_fill = pd_ids[0]     # not-PD record AFTER a PD one, one visit off
    subj_reversal = pd_ids[1]         # not-PD record AFTER a PD one, exactly matched
    subj_conflict = pd_ids[2]         # the two label sources disagree
    subj_prodromal = pd_ids[3]        # carries the rare third value at one visit
    subj_converter = pd_ids[4]        # genuinely not-PD early, PD later

    imaging_rows, clin_rows, prim_rows, hist_rows, status_rows, updrs_rows = [], [], [], [], [], []

    for i, p in enumerate(patnos):
        # --- 2-4 imaging visits, occasionally skipping one, ages advancing ~1yr ---
        n_visits = int(rng.integers(2, 5))
        idxs = sorted(rng.choice(len(SYNTH_VISITS), size=n_visits, replace=False).tolist())
        if i % 5 == 0 and len(SYNTH_VISITS) >= 3:
            idxs = [0, 2, 4][:max(n_visits, 2)]
        # The two label-inconsistency cases get fixed visits, so the branches they
        # exist to exercise fire on every seed rather than when the draw obliges.
        if p == subj_forward_fill:
            idxs = [0, 2, 4]
        elif p == subj_reversal:
            idxs = [0, 2, 3]

        for vi in idxs:
            row = {
                c_patno: p,
                c_event: SYNTH_VISITS[vi],
                c_age: round(baseline_age[p] + vi * 1.0 + float(rng.normal(0, 0.05)), 2),
                c_sex: sex[p],
            }
            # Mild, time-growing shrinkage for PD subjects so the w-scores land
            # mostly negative, as a patient cohort should.
            burden = (0.04 * vi + 0.05) if is_pd[p] else 0.0
            for region, col in region_cols.items():
                base = region.split("_", 1)[1]
                if base in cortical:
                    row[col] = round(float(rng.uniform(2.0, 3.5)) * (1.0 - burden), 4)
                else:
                    row[col] = round(float(rng.uniform(500, 8000)) * (1.0 - burden), 2)
            for extra in SYNTH_EXTRA_FS_COLUMNS:
                row[extra] = round(float(rng.uniform(500, 8000)), 2)
            imaging_rows.append(row)

        # --- Participant status: the control value is the configured one ---
        status_rows.append({
            c_patno: p,
            c_cohort: SYNTH_COHORT_PD if is_pd[p] else PPMI_COLUMNS["hc_cohort_value"],
            c_sex: sex[p],
        })

        # --- Diagnosis visits deliberately offset from the imaging visits ---
        if is_pd[p]:
            dx_idxs = sorted(set([0, 2, 4]) | set(idxs[:1]))
        else:
            dx_idxs = sorted(set([0, 1, 3]) | set(idxs[:1]))
        # PD at visit 0, then a not-PD record later. For subj_forward_fill that
        # later record sits one visit off the scans at V2 and V4, so the nearest
        # fallback picks it up and only forward_fill_pd can correct it. For
        # subj_reversal it lands on the V2 scan EXACTLY, which must be flagged and
        # left alone, while the V3 scan behind it is still forward-filled.
        if p == subj_forward_fill:
            dx_idxs = [0, 3]
        elif p == subj_reversal:
            dx_idxs = [0, 2]

        for vi in dx_idxs:
            if is_pd[p]:
                label = SYNTH_DX_PD
                if p == subj_converter and vi == 0:
                    label = SYNTH_DX_NOT_PD
                if p == subj_prodromal and vi == 0:
                    label = SYNTH_DX_PRODROMAL
                if p == subj_forward_fill and vi == 3:
                    label = SYNTH_DX_NOT_PD
                if p == subj_reversal and vi == 2:
                    label = SYNTH_DX_NOT_PD
            else:
                label = SYNTH_DX_NOT_PD

            clin_rows.append({c_patno: p, c_event: SYNTH_VISITS[vi], c_clin: label})

            # The primary research label agrees except on the conflict subject, and
            # is missing at one visit per subject so single-source visits exist too.
            if p == subj_conflict and vi == 2:
                prim_label = SYNTH_DX_NOT_PD if label == SYNTH_DX_PD else SYNTH_DX_PD
            else:
                prim_label = label
            if not (vi == dx_idxs[-1] and i % 3 == 0):
                prim_rows.append({c_patno: p, c_event: SYNTH_VISITS[vi], c_prim: prim_label})

        # --- The history file: presence IS the membership signal ---
        if is_pd[p]:
            hist_rows.append({
                c_patno: p,
                c_event: SYNTH_VISITS[0],
                c_hist: f"SYNTH_MARKER_{i:03d}",
            })

        # --- UPDRS: OFF for most visits, ON-only for a few, both for some ---
        for vi in idxs:
            stage = float(min(5, max(0, round(rng.normal(2.0 + 0.3 * vi, 0.6))))) if is_pd[p] else 0.0
            if i % 4 == 0:
                updrs_rows.append({c_patno: p, c_event: SYNTH_VISITS[vi],
                                   c_state: UPDRS_STATE_ON, c_nhy: stage})
            else:
                updrs_rows.append({c_patno: p, c_event: SYNTH_VISITS[vi],
                                   c_state: UPDRS_STATE_OFF, c_nhy: stage})
                if i % 3 == 0:
                    updrs_rows.append({c_patno: p, c_event: SYNTH_VISITS[vi],
                                       c_state: UPDRS_STATE_ON, c_nhy: max(0.0, stage - 1)})

    files = {
        "synthetic_imaging_fs7.csv": pd.DataFrame(imaging_rows),
        "synthetic_clinical_diagnosis.csv": pd.DataFrame(clin_rows),
        "synthetic_primary_research_diagnosis.csv": pd.DataFrame(prim_rows),
        "synthetic_pd_diagnosis_history.csv": pd.DataFrame(hist_rows),
        "synthetic_participant_status.csv": pd.DataFrame(status_rows),
        "synthetic_updrs.csv": pd.DataFrame(updrs_rows),
    }
    for name, frame in files.items():
        frame.to_csv(dest / name, index=False)
    return dest


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
# Check which configured column names are still placeholders.
def check_placeholders(keys):
    """Return the PPMI_COLUMNS keys among keys that are still unfilled placeholders."""
    return [k for k in keys if str(PPMI_COLUMNS[k]).startswith(PLACEHOLDER_PREFIX)]


# Save the output CSV while refusing to overwrite a different cohort's filename.
def save_output(out_df, out_dir):
    """Write the cohort CSV, refusing any of the other cohorts' filenames.

    Same guard as prep_adni's: the other outputs are verified files belonging to
    different studies, and overwriting one from here would destroy a cohort while
    reporting success.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if OUT_CSV_NAME in PROTECTED_OUTPUT_NAMES:
        print(f"  [STOP] Refusing to write to '{OUT_CSV_NAME}' — that is another "
              f"cohort's output filename.")
        return None
    path = out_dir / OUT_CSV_NAME
    out_df.to_csv(path, index=False)
    return path


# Run the full PPMI preprocessing pipeline and write the PD-ready CSV.
def main(input_dir=None, out_dir=None, ground_truth=None, allow_placeholders=False, icv=False, export_controls=False):
    """Run the conversion: raw PPMI files in, one model-ready PD cohort CSV out.

    Returns 0 on success and 1 on any [STOP]. Every stage that can go wrong stops and
    returns rather than continuing on data it cannot vouch for, matching prep_adni.

    allow_placeholders is set only by --self-test, where PPMI_COLUMNS's placeholder
    strings ARE the synthetic file's headers and are therefore correct.
    """
    print("=" * 72)
    print("prep_ppmi.py — PPMI FreeSurfer 7 preprocessor (separate from OASIS-3/ADNI)")
    print("=" * 72)

    # --- Region order: 82, and optionally checked against the project's canon ---
    assert len(REGION_ORDER) == 82, f"REGION_ORDER has {len(REGION_ORDER)} entries, expected 82"
    gt_path = ground_truth if ground_truth is not None else GROUND_TRUTH_JSON
    if gt_path is None:
        print(f"[WARNING] No ground_truth_params.json given (--ground-truth), so the")
        print(f"          region order was NOT cross-checked against the project's")
        print(f"          canonical list — only against prep_oasis.REGION_ORDER (82).")
    else:
        with open(gt_path) as f:
            gt = json.load(f)
        if gt["region_order"] != REGION_ORDER:
            print(f"[STOP] REGION_ORDER does not match the given ground_truth_params.json")
            return 1
        print(f"[OK] Region order matches ground_truth_params.json (82 regions)")

    # --- The input directory is supplied, never hardcoded ---
    input_dir = input_dir or PPMI_INPUT_DIR
    if not input_dir:
        print(f"[STOP] No input directory. Pass --input-dir, set the PPMI_DATA_DIR")
        print(f"       environment variable, or set PPMI_INPUT_DIR at the top of this")
        print(f"       file. No path is hardcoded here on purpose.")
        return 1
    if not Path(input_dir).is_dir():
        print(f"[STOP] Input directory does not exist or is not a directory.")
        return 1
    out_dir = out_dir or input_dir

    # --- Refuse to run on placeholders that are pretending to be column names ---
    if not allow_placeholders:
        unfilled = check_placeholders([k for k in PPMI_COLUMNS.keys() if icv or k != "icv"])
        if unfilled:
            print(f"[STOP] PPMI_COLUMNS still holds placeholders for: {unfilled}")
            print(f"       Fill that block in with the real column names and re-run.")
            print(f"       (python prep_ppmi.py --self-test works with placeholders.)")
            return 1

    # ---------------------------------------------------------------- discovery
    print(f"\n[STEP 0] Locating input tables by the columns they carry")
    roles, headers, problems = discover_input_files(input_dir)
    for role in REQUIRED_ROLES + OPTIONAL_ROLES:
        print(f"  {role:<20} {'-> ' + roles[role].name if role in roles else '(not found)'}")
    if problems:
        print(f"\n  [STOP] Input discovery is ambiguous or incomplete:")
        for p in problems:
            print(f"    - {p}")
        return 1

    # ---------------------------------------------------------------- imaging
    print(f"\n[STEP 1] Imaging table and region mapping")
    fs = pd.read_csv(roles["imaging"], low_memory=False)
    print(f"  Rows: {len(fs)}, columns: {len(fs.columns)}")

    c_patno, c_event = PPMI_COLUMNS["patno"], PPMI_COLUMNS["event_id"]
    for key in ("patno", "event_id"):
        if PPMI_COLUMNS[key] not in fs.columns:
            print(f"  [STOP] PPMI_COLUMNS['{key}'] is not a column of the imaging table.")
            return 1

    if icv:
        c_icv = PPMI_COLUMNS["icv"]
        if str(c_icv).startswith(PLACEHOLDER_PREFIX):
            print(f"  [STOP] --icv needs PPMI_COLUMNS['icv'] filled in with the head-size column name.")
            return 1
        if c_icv not in fs.columns:
            print(f"  [STOP] PPMI_COLUMNS['icv'] is not a column of the imaging table.")
            return 1
        fs["_icv"] = pd.to_numeric(fs[c_icv], errors="coerce")

    col_map, missing, unrecognised, ignored, n_non_region = build_column_map(fs.columns)
    print(f"  Mapped: {len(col_map)} / 82 regions")
    print(f"  Hemisphere-tagged structures outside the 82, skipped by name: {len(ignored)}")
    if ignored:
        print(f"    {sorted(ignored)}")
    print(f"  Columns with no hemisphere prefix (identifiers, visit codes, globals): "
          f"{n_non_region}")

    if missing:
        print(f"\n  [STOP] {len(missing)} of our 82 regions matched no column:")
        for region in missing[:15]:
            hemi, base = region.split("_", 1)
            print(f"    {region} — expected something like "
                  f"'{'lh' if hemi == 'L' else 'rh'}_{base}_thickness' or "
                  f"'{'Left' if hemi == 'L' else 'Right'}_{base.capitalize()}_volume'")
        print(f"\n  Fix: add the file's spelling to REGION_NAME_OVERRIDE, or extend")
        print(f"  MEASURE_SUFFIXES / HEMI_PREFIXES, then re-run. Do not drop the region.")
        return 1

    if unrecognised:
        print(f"\n  [STOP] {len(unrecognised)} hemisphere-tagged columns matched neither")
        print(f"  our 82 regions nor NON_DK_STRUCTURES. They are NOT dropped silently:")
        for col, target in unrecognised[:20]:
            print(f"    '{col}' — normalised to '{target}'")
        print(f"\n  Fix: if one of these IS one of our regions under another spelling,")
        print(f"  add it to REGION_NAME_OVERRIDE. If it is a structure we do not model,")
        print(f"  add its normalised name to NON_DK_STRUCTURES. Then re-run.")
        return 1

    if len(set(col_map.values())) != 82:
        print(f"  [STOP] Only {len(set(col_map.values()))} distinct columns for 82 "
              f"regions — one column is being reused for two regions.")
        return 1
    print(f"  [OK] All 82 regions mapped to 82 distinct columns")

    # --- One imaging row per (subject, visit); the solver cannot take two states ---
    region_cols = [col_map[r] for r in REGION_ORDER]
    vals = fs[region_cols].apply(pd.to_numeric, errors="coerce")
    fs["_n_missing"] = vals.isna().sum(axis=1)
    fs["_row_mean"] = vals.mean(axis=1)
    before = len(fs)
    fs = (
        fs.sort_values([c_patno, c_event, "_n_missing", "_row_mean"], kind="mergesort")
          .drop_duplicates(subset=[c_patno, c_event], keep="first")
          .reset_index(drop=True)
    )
    if before != len(fs):
        print(f"  Same-visit duplicate rows removed (fewest missing regions first, then "
              f"lowest row mean): {before - len(fs)}")
    print(f"  Scans retained: {len(fs)} across {fs[c_patno].nunique()} subjects")

    # ---------------------------------------------------------------- covariates
    print(f"\n[STEP 2] Covariates and time")
    age_frame = collect_from_all(headers, ["patno", "event_id", "age_at_visit"])
    sex_frame = collect_from_all(headers, ["patno", "sex"])
    if age_frame.empty:
        print(f"  [STOP] No table carries PPMI_COLUMNS['patno'], ['event_id'] and "
              f"['age_at_visit'] together —")
        print(f"         without an age per visit there is no time axis (time_years is")
        print(f"         age at visit minus baseline age) and no age covariate.")
        return 1
    if sex_frame.empty:
        print(f"  [STOP] No table carries PPMI_COLUMNS['patno'] and ['sex'] together.")
        return 1

    fs, sex_values, n_sex_inconsistent = attach_covariates(fs, age_frame, sex_frame)
    if len(sex_values) != 2:
        print(f"  [STOP] The sex column holds {len(sex_values)} distinct values "
              f"{[str(v) for v in sex_values[:10]]} — expected exactly 2.")
        print(f"         More than 2 is not binned automatically: which values collapse")
        print(f"         together is a decision about the data, not a formatting detail.")
        print(f"         Fewer than 2 makes the sex column a constant, which is collinear")
        print(f"         with the intercept and leaves the regression rank-deficient.")
        return 1
    if n_sex_inconsistent:
        print(f"  [WARNING] {n_sex_inconsistent} subjects carry more than one sex value; "
              f"the first was used.")
    print(f"  Sex coding used for the indicator: "
          f"{{{str(sex_values[0])}: 0, {str(sex_values[1])}: 1}} "
          f"(which value is 1 is arbitrary; the adjustment is the same either way)")

    n_age = int(fs["_age_at_visit"].notna().sum())
    n_sex = int(fs["_sex01"].notna().sum())
    print(f"  Scans with an age at visit: {n_age} / {len(fs)} "
          f"({100.0 * n_age / max(len(fs), 1):.1f}%)")
    print(f"  Scans with a sex indicator: {n_sex} / {len(fs)} "
          f"({100.0 * n_sex / max(len(fs), 1):.1f}%)")

    # ---------------------------------------------------------------- visit sequence
    print(f"\n[STEP 3] Visit sequence (reconstructed from the data, not hardcoded)")
    dx_clin = pd.read_csv(roles["clinical_diag"], low_memory=False)
    dx_prim = pd.read_csv(roles["primary_diag"], low_memory=False)
    history = pd.read_csv(roles["pd_history"], low_memory=False)

    for frame, role in ((dx_clin, "clinical_diag"), (dx_prim, "primary_diag")):
        for key in ("patno", "event_id"):
            if PPMI_COLUMNS[key] not in frame.columns:
                print(f"  [STOP] PPMI_COLUMNS['{key}'] is not a column of the {role} table.")
                return 1
    if PPMI_COLUMNS["patno"] not in history.columns:
        print(f"  [STOP] PPMI_COLUMNS['patno'] is not a column of the pd_history table.")
        return 1

    all_events = pd.unique(pd.concat([
        fs[c_event], dx_clin[c_event], dx_prim[c_event]
    ], ignore_index=True).dropna())
    rank, rank_source, unorderable = build_event_sequence(age_frame, all_events)
    n_age_ranked = sum(1 for v in rank_source.values() if v == "age")
    print(f"  Distinct visit codes: {len(all_events)}")
    print(f"  Placed by median within-subject age offset: {n_age_ranked}")
    print(f"  Placed by embedded visit number: "
          f"{sum(1 for v in rank_source.values() if v == 'token')}")
    if unorderable:
        print(f"\n  [STOP] {len(unorderable)} visit codes could be placed by neither route: "
              f"{sorted(map(str, unorderable))[:15]}")
        print(f"  They carry no age anywhere in the input and no embedded number, so")
        print(f"  their position in the visit sequence is unknown. Appending them to the")
        print(f"  end would make them the 'nearest' visit for every late scan.")
        return 1
    print(f"  Sequence: {[e for e, _ in sorted(rank.items(), key=lambda kv: kv[1])]}")

    # ---------------------------------------------------------------- reconciliation
    c_hist = PPMI_COLUMNS["pd_history_marker_col"]
    member_patnos = set(history.loc[history[c_hist].notna(), c_patno].dropna().unique())
    print(f"\n  Subjects listed by the diagnosis-history file (non-null marker): "
          f"{len(member_patnos)}")

    dx, rec = reconcile_diagnoses(dx_clin, dx_prim, member_patnos)
    report_reconciliation(rec)
    if not rec["clin_values"] or not rec["prim_values"]:
        print(f"\n  [STOP] Could not decide which label value means Parkinson's from at")
        print(f"  least one of the two sources (needs precision >= "
              f"{PD_LABEL_PRECISION_MIN}, per-value")
        print(f"  recall >= {PD_LABEL_VALUE_RECALL_MIN}, combined recall >= "
          f"{PD_LABEL_RECALL_MIN} against the history file).")
        print(f"  The tables above are the evidence. Nothing is guessed from here.")
        return 1

    # ---------------------------------------------------------------- the join
    print(f"\n[STEP 5] Scan-to-diagnosis join (exact visit code, then nearest)")
    matched = match_diagnosis_to_scans(fs, dx, rank)
    forward_mask, n_reversal = forward_fill_pd(fs, matched, rank, dx)
    direct_pd = _is(matched["_dx_is_pd"], True)
    pd_mask = direct_pd | forward_mask

    if (matched["_dx_route"] == "none").all():
        print(f"  [STOP] Not one scan matched a diagnosis record. Compare the subject-ID")
        print(f"  shapes below (digits as #, letters as A; raw ids are never printed):")
        print(f"    imaging table:  {id_format_sample(fs[c_patno])}")
        print(f"    clinical table: {id_format_sample(dx_clin[c_patno])}")
        return 1

    print(f"  PD-labelled scans: {int(pd_mask.sum())} "
          f"(direct: {int(direct_pd.sum())}, forward-filled: {int(forward_mask.sum())})")
    if n_reversal:
        print(f"  [WARNING] {n_reversal} scans carry an exactly-matched not-PD label at a")
        print(f"            visit AFTER that subject's first PD visit. Parkinson's does")
        print(f"            not reverse, so this is a data inconsistency. They are left")
        print(f"            as not-PD (an exact same-visit label is not overridden) and")
        print(f"            flagged here rather than quietly forward-filled.")

    # ---------------------------------------------------------------- controls
    print(f"\n[STEP 6] Control group")
    control_patnos, stop_reason = load_control_subjects(roles.get("participant_status"))
    if stop_reason:
        print(f"  [STOP] {stop_reason}")
        return 1
    control_mask = fs[c_patno].isin(control_patnos)

    # --- A subject cannot be both the reference and the disease ---
    overlap = control_mask & pd_mask
    if overlap.any():
        n_overlap_subjects = fs.loc[overlap, c_patno].nunique()
        print(f"  [WARNING] {n_overlap_subjects} subjects are in the healthy-control "
              f"cohort AND carry a PD")
        print(f"            label. They are removed from the CONTROL group (a control "
              f"with a PD")
        print(f"            label is not a clean reference) and kept in the patient group.")
        control_mask = control_mask & ~fs[c_patno].isin(fs.loc[overlap, c_patno].unique())

    print(f"  Control scans: {int(control_mask.sum())} across "
          f"{fs.loc[control_mask, c_patno].nunique()} subjects")
    if int(control_mask.sum()) < MIN_CONTROL_SCANS:
        print(f"  [STOP] Fewer than {MIN_CONTROL_SCANS} control scans — the control mean")
        print(f"         and residual SD would be too unstable for a w-score to mean "
              f"anything.")
        return 1
    if int(pd_mask.sum()) < MIN_PATIENT_SCANS:
        print(f"  [STOP] Fewer than {MIN_PATIENT_SCANS} PD scans.")
        return 1

    # ---------------------------------------------------------------- w-scores
    print(f"\n[STEP 7] Age-at-scan- and sex-adjusted w-scores "
          f"(fit on {int(control_mask.sum())} control scans)")
    wscores = compute_wscores_adjusted_ppmi(fs, col_map, control_mask, icv=icv)
    ctrl_rows = control_mask & wscores.notnull().all(axis=1)
    ctrl_counts = fs.loc[ctrl_rows, c_patno].value_counts()
    print(f"  Control subjects with 2+ scans and complete w-scores: {int((ctrl_counts >= 2).sum())} "
          f"(of {len(ctrl_counts)} with 1+)")
    n_nan = int(wscores.isnull().sum().sum())
    if n_nan:
        print(f"  {n_nan} NaN w-score cells (missing measurements or covariates) — "
              f"affected rows are dropped below.")

    # ---------------------------------------------------------------- stage
    pd_df = fs[pd_mask].copy()
    nhy_report, nhy = {}, None
    if "updrs" in roles:
        updrs = pd.read_csv(roles["updrs"], low_memory=False)
        if all(PPMI_COLUMNS[k] in updrs.columns for k in ("patno", "event_id", "updrs_nhy")):
            nhy, nhy_report = select_nhy_offstate(updrs)

    n_with_stage = 0
    if nhy is not None:
        keys = pd.MultiIndex.from_arrays([pd_df[c_patno], pd_df[c_event]])
        n_with_stage = int(nhy.set_index([c_patno, c_event])["_nhy"].reindex(keys).notna().sum())
    report_nhy(nhy_report, n_with_stage, len(pd_df))

    # ---------------------------------------------------------------- assemble
    print(f"\n[STEP 9] Output assembly")
    pd_w = wscores[pd_mask].copy()

    out_df = pd.DataFrame()
    out_df["patient_id"] = ("PPMI" + pd_df[c_patno].astype(str)).values
    out_df["time_years"] = pd_df["time_years"].values
    for region in REGION_ORDER:
        out_df[region] = pd_w[region].values

    before = len(out_df)
    out_df = out_df.dropna()
    if before != len(out_df):
        print(f"  Dropped {before - len(out_df)} scans with an incomplete w-score row "
              f"or no time")

    before = len(out_df)
    out_df = out_df.drop_duplicates(subset=["patient_id", "time_years"], keep="first")
    if before != len(out_df):
        print(f"  [WARNING] {before - len(out_df)} duplicate (patient_id, time_years) rows "
              f"survived the per-visit dedup — investigate, this should be 0")

    out_df = out_df.sort_values(["patient_id", "time_years"]).reset_index(drop=True)
    if out_df.empty:
        print(f"  [STOP] No PD scan survived with a complete w-score row.")
        return 1

    # ---------------------------------------------------------------- diagnostics
    counts = out_df["patient_id"].value_counts()
    vals = out_df[REGION_ORDER].values
    print(f"\n[DIAGNOSTICS] after dropping incomplete rows")
    print(f"  PD patients with >=1 scan: {len(counts)}")
    print(f"  PD patients with 2+ scans: {int((counts >= 2).sum())}")
    print(f"  PD patients with 3+ scans: {int((counts >= 3).sum())}")
    print(f"  Timepoints per patient: min={counts.min()}, max={counts.max()}, "
          f"mean={counts.mean():.1f}")
    print(f"  Time range (years): {out_df['time_years'].min():.2f} — "
          f"{out_df['time_years'].max():.2f}")

    # --- t = 0 is the subject's first RETAINED SCAN, which need not be their first
    #     PD-labelled one, so some trajectories legitimately begin after zero ---
    first_t = out_df.groupby("patient_id")["time_years"].min()
    n_late = int((first_t > 1e-9).sum())
    print(f"  Patients whose first PD-labelled scan is after t=0: {n_late} / {len(first_t)}")
    print(f"    (t=0 is each subject's first retained scan, matching prep_adni; a")
    print(f"     converter's early pre-diagnosis scans are the reference for their own")
    print(f"     time axis but are not themselves in the patient cohort.)")
    print(f"  W-score range: {vals.min():.3f} — {vals.max():.3f}")
    n_neg = int((vals < 0).sum())
    print(f"  Region-timepoints with negative w-score (MORE atrophy than controls): "
          f"{n_neg} / {vals.size} ({100.0 * n_neg / vals.size:.1f}%)")
    if n_neg < 0.5 * vals.size:
        print(f"  [WARNING] Fewer than half are negative — unexpected for a patient "
              f"cohort.")
    print(f"  The two zero-share lines below describe ALL PD patients in the output file, before")
    print(f"  any split. They are an input description; no model outcome is computed from them.")
    n_zero = int((vals >= 0).sum())
    print(f"  Region-timepoints at burden x = 0 (w-score >= 0, no atrophy): "
          f"{n_zero} / {vals.size} ({100.0 * n_zero / vals.size:.1f}%)")
    pair_flags = []
    for _, g in out_df.groupby("patient_id", sort=False):
        xg = atrophy_score_normalize(g[REGION_ORDER].values)
        if len(xg) > 1:
            pair_flags.append(((xg[1:] == 0) & (xg[:-1] == 0)).ravel())
    if pair_flags:
        pair_flags = np.concatenate(pair_flags)
        print(f"  Region-pairs at x = 0 in both of two consecutive scans: "
              f"{int(pair_flags.sum())} / {pair_flags.size} ({100.0 * pair_flags.mean():.1f}%)")

    # ---------------------------------------------------------------- burden preview
    print(f"\n[BURDEN SCALE PREVIEW] imported Z_CAP={Z_CAP} and atrophy_score_normalize "
          f"from prep_oasis")
    print(f"  PREVIEW ONLY — the saved CSV holds RAW w-scores. pipeline.py applies this")
    print(f"  transform on load, so applying it here as well would double-apply it.")
    report_atrophy_score_transform(vals, label="PPMI PD output rows")

    # ---------------------------------------------------------------- yield + save
    report_join_yield(fs, matched, forward_mask, pd_mask, out_df, matched["_dx_distance"])

    expected = ["patient_id", "time_years"] + REGION_ORDER
    assert list(out_df.columns) == expected, "output column order != patient_id, time_years, REGION_ORDER"

    path = save_output(out_df, out_dir)
    if path is None:
        return 1
    print(f"\n[SAVED] {path}")
    print(f"  {out_df.shape[0]} rows x {out_df.shape[1]} columns")
    if export_controls:
        if HC_CSV_NAME in PROTECTED_OUTPUT_NAMES or HC_CSV_NAME == OUT_CSV_NAME:
            print(f"  [STOP] Refusing to write the control export to '{HC_CSV_NAME}' — that is another "
                  f"output's filename.")
            return 1
        hc_df = pd.DataFrame()
        hc_df["patient_id"] = ("PPMI" + fs.loc[control_mask, c_patno].astype(str)).values
        hc_df["time_years"] = fs.loc[control_mask, "time_years"].values
        hc_w = wscores[control_mask]
        for region in REGION_ORDER:
            hc_df[region] = hc_w[region].values
        hc_df = hc_df.dropna().drop_duplicates(subset=["patient_id", "time_years"])
        hc_counts = hc_df["patient_id"].value_counts()
        hc_df = hc_df[hc_df["patient_id"].isin(hc_counts[hc_counts >= 2].index)]
        hc_df = hc_df.sort_values(["patient_id", "time_years"]).reset_index(drop=True)
        hc_path = Path(out_dir) / HC_CSV_NAME
        hc_df.to_csv(hc_path, index=False)
        print(f"\n[HC EXPORT] {hc_path}")
        print(f"  {hc_df.shape[0]} control scans from {hc_df['patient_id'].nunique()} controls with 2+ scans")
        print(f"  RAW w-scores, before any clip. These controls also define the reference,")
        print(f"  so their w-scores are in-sample. Used only for the measurement-noise estimate.")
    print(f"  Column order matches REGION_ORDER: "
          f"{list(out_df.columns[2:]) == REGION_ORDER}")
    print(f"  RAW w-scores, unflipped and unscaled — pipeline.py applies")
    print(f"  atrophy_score_normalize on load, exactly once.")
    print(f"  OASIS-3's and ADNI's outputs are untouched — these cohorts are NOT")
    print(f"  harmonised and must not be concatenated.")
    covariates = ["age_at_scan", "sex"] + (["icv"] if icv else [])
    print(f"  [MANIFEST] {write_manifest(path, 'prep_ppmi.py', {'covariates': covariates, 'icv': icv, 'export_controls': export_controls}, roles.values())}")
    if export_controls:
        hc_opts = {'covariates': covariates, 'icv': icv, 'export_controls': True, 'cohort': 'healthy controls, 2+ scans'}
        print(f"  [MANIFEST] {write_manifest(Path(out_dir) / HC_CSV_NAME, 'prep_ppmi.py', hc_opts, roles.values())}")
    return 0


def check_age_precision(input_dir=None):
    input_dir = input_dir or PPMI_INPUT_DIR
    if not input_dir or not Path(input_dir).is_dir():
        print("[STOP] No usable input directory. Pass --input-dir.")
        return 1
    unfilled = check_placeholders(["patno", "event_id", "age_at_visit"])
    if unfilled:
        print(f"[STOP] PPMI_COLUMNS still holds placeholders for: {unfilled}")
        return 1
    c_patno, c_event, c_age = (PPMI_COLUMNS[k] for k in ("patno", "event_id", "age_at_visit"))
    paths = sorted(p for p in Path(input_dir).glob("*.csv") if p.is_file())
    headers = {p: read_header(p) for p in paths}
    frame = collect_from_all(headers, ["patno", "event_id", "age_at_visit"])
    if frame.empty:
        print("[STOP] No table carries patno, event_id and age_at_visit together.")
        return 1
    frame[c_age] = pd.to_numeric(frame[c_age], errors="coerce")
    ages = frame[c_age].dropna()
    print("[AGE PRECISION] group-level numbers only")
    print(f"  age_at_visit values: {len(ages)} (missing or non-numeric: {int(frame[c_age].isna().sum())})")
    if not len(ages):
        return 1
    frac = (ages - np.round(ages)).abs() > 1e-9
    print(f"  share with a fractional part: {100.0 * float(frac.mean()):.1f}%")
    places = ages.map(lambda v: len(np.format_float_positional(float(v), trim="-").partition(".")[2]))
    dist = places.value_counts().sort_index()
    print(f"  distinct decimal places: {len(dist)}")
    for n_places, n in dist.items():
        print(f"    {int(n_places)} decimal places: {100.0 * n / len(places):.1f}% of values")
    per_visit = frame.dropna(subset=[c_patno, c_event, c_age]).groupby([c_patno, c_event])[c_age].median().reset_index()
    gaps = per_visit.sort_values([c_patno, c_age]).groupby(c_patno)[c_age].diff().dropna()
    if not len(gaps):
        print("  no subject has two visits with an age, so no gaps")
        return 0
    q1, med, q3 = (float(v) for v in np.percentile(gaps, [25, 50, 75]))
    print(f"  gaps between consecutive visits, years (n={len(gaps)}): median {med:.3f}, "
          f"quartiles {q1:.3f} to {q3:.3f}")
    print(f"  gaps of zero or less: {int((gaps <= 0).sum())}")
    return 0


def check_aging_removed():
    import contextlib
    import io
    rng = np.random.default_rng(11)
    n_sub, n_scan, slope = 300, 3, -0.10
    sub = np.repeat(np.arange(n_sub), n_scan)
    base = rng.uniform(50, 80, n_sub)
    age = base[sub] + np.tile(np.arange(n_scan, dtype=np.float64), n_sub)
    effect = rng.normal(0.0, 1.0, n_sub)
    df = pd.DataFrame({"_age_at_visit": age, "_baseline_age": base[sub],
                       "_sex01": rng.integers(0, 2, n_sub).astype(np.float64)[sub]})
    col_map = {}
    for i, region in enumerate(REGION_ORDER):
        df[f"v{i}"] = 5.0 + slope * age + effect[sub] + rng.normal(0.0, 0.2, len(df))
        col_map[region] = f"v{i}"
    controls = np.ones(len(df), dtype=bool)

    def drift(frame):
        with contextlib.redirect_stdout(io.StringIO()):
            w = compute_wscores_adjusted_ppmi(frame, col_map, controls)
        per_scan = w[REGION_ORDER].values.mean(axis=1).reshape(n_sub, n_scan)
        return float((per_scan[:, 1:] - per_scan[:, :-1]).mean())

    new = drift(df)
    old = drift(df.assign(_age_at_visit=df["_baseline_age"]))
    assert abs(new) < 0.02, f"age-at-scan adjustment left control drift {new:.4f} per year"
    assert old < -0.05, f"baseline-age adjustment should leave drift near -0.1, got {old:.4f}; the check cannot tell the two apart"
    print(f"[AGING CHECK] control w-score drift per year with a planted slope of {slope}: "
          f"age at scan {new:+.4f}, baseline age {old:+.4f}")


# Run an end-to-end synthetic validation of the whole PPMI pipeline.
def self_test():
    """Generate a synthetic cohort, run the whole pipeline on it, check the output.

    Uses no real data and no real column names: the synthetic headers come from
    PPMI_COLUMNS, whatever it currently holds. Returns 0 if every assertion passes.
    """
    print("#" * 72)
    print("# SELF-TEST — synthetic data only. No real PPMI file is read.")
    print("#" * 72)
    with tempfile.TemporaryDirectory(prefix="prep_ppmi_selftest_") as tmp:
        data_dir = generate_synthetic_ppmi(Path(tmp) / "input")
        out_dir = Path(tmp) / "output"
        code = main(input_dir=data_dir, out_dir=out_dir, allow_placeholders=True, export_controls=True)
        if code != 0:
            print("\n[SELF-TEST] FAILED — main() stopped; see the [STOP] above.")
            return 1

        out = pd.read_csv(out_dir / OUT_CSV_NAME)
        expected = ["patient_id", "time_years"] + REGION_ORDER
        assert list(out.columns) == expected, "column order does not match the required schema"
        assert len(out.columns) == 84, f"expected 84 columns, got {len(out.columns)}"
        assert not out.isnull().values.any(), "output holds NaNs"
        assert out["patient_id"].astype(str).str.startswith("PPMI").all(), "patient_id not prefixed"
        assert (out["time_years"] >= 0).all(), "negative time_years"
        counts = out["patient_id"].value_counts()
        assert int((counts >= 2).sum()) >= 1, "no patient has 2+ timepoints"
        assert np.isfinite(out[REGION_ORDER].values).all(), "non-finite w-scores"
        hc = pd.read_csv(out_dir / HC_CSV_NAME)
        assert list(hc.columns) == expected and not hc.isnull().values.any(), "control export schema or NaNs"
        assert (hc["patient_id"].value_counts() >= 2).all(), "control export holds a single-scan subject"
        assert not set(hc["patient_id"]) & set(out["patient_id"]), "a subject is in both the PD and control exports"
        import json as _json
        from prep_oasis import file_sha256 as _sha
        hm = _json.loads((out_dir / (HC_CSV_NAME + ".manifest.json")).read_text())
        assert hm["output_sha256"] == _sha(out_dir / HC_CSV_NAME) and hm["options"]["cohort"].startswith("healthy"), "control export manifest wrong"
        check_aging_removed()
        import contextlib
        import io
        PROTECTED_OUTPUT_NAMES.add(HC_CSV_NAME)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                blocked = main(input_dir=data_dir, out_dir=Path(tmp) / "blocked", allow_placeholders=True, export_controls=True)
        finally:
            PROTECTED_OUTPUT_NAMES.discard(HC_CSV_NAME)
        assert blocked == 1 and not (Path(tmp) / "blocked" / HC_CSV_NAME).exists(), "control export ignored the protected-name guard"
        assert HC_CSV_NAME not in PROTECTED_OUTPUT_NAMES and HC_CSV_NAME != OUT_CSV_NAME, "control export name collides with another output"

        print("\n[SELF-TEST] PASSED")
        print(f"  schema: {len(out.columns)} columns = patient_id, time_years, 82 regions")
        print(f"  rows: {len(out)}, patients: {len(counts)}, "
              f"with 2+ timepoints: {int((counts >= 2).sum())}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input-dir", default=None,
                        help="directory holding the PPMI CSV exports (no default path "
                             "is hardcoded; PPMI_DATA_DIR is also read)")
    parser.add_argument("--out-dir", default=None,
                        help="where to write the cohort CSV (default: the input directory)")
    parser.add_argument("--ground-truth", default=None,
                        help="optional ground_truth_params.json to cross-check the region order")
    parser.add_argument("--self-test", action="store_true",
                        help="generate synthetic data and run end to end; reads no real file")
    parser.add_argument("--icv", action="store_true",
                        help="add a head-size covariate (PPMI_COLUMNS['icv']) to the w-score adjustment. Off by default.")
    parser.add_argument("--export-controls", action="store_true",
                        help="also write Hc_atrophy_PPMI.csv (raw w-scores of controls with 2+ scans) for the measurement-noise estimate. Off by default.")
    parser.add_argument("--check-age-precision", action="store_true",
                        help="print group-level age_at_visit precision and visit-gap statistics, then exit")
    args = parser.parse_args()

    if args.self_test:
        sys.exit(self_test())
    if args.check_age_precision:
        sys.exit(check_age_precision(args.input_dir))
    sys.exit(main(input_dir=args.input_dir, out_dir=args.out_dir,
                  ground_truth=args.ground_truth, icv=args.icv, export_controls=args.export_controls))
