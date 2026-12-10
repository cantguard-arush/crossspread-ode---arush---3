"""Allowlist filter for real-run output before anything is pasted into an AI tool.

Usage: cmd /c "python <script> ... 2>&1 | python check_paste.py"

A line passes only if it matches one of the approved aggregate formats below, which are the
exact print formats of RUN_SHEET.md steps 1 (prep_adni.py), 2a (fill_ppmi_columns.py and
prep_ppmi.py --check-age-precision), 2b (prep_ppmi.py) and 5 (pipeline.py --train-checks). Every other line prints as
"[line withheld]". Inside an approved line, any count under 10 prints as "<10", and a percentage
on the same line as a masked count prints as "--". File paths print as "[path]". A Python
traceback is reduced to its last line; that line's message is withheld if it holds a digit or
an id. The [TRAIN CHECKS JSON] line passes only if every key is a known descriptor key and every
value is a number, a list of numbers, true/false or null; its counts under 10 print as "<10".
Any line matching an id pattern is withheld even if its format is approved, and the exit code
is then 1. A summary line at the end gives how many lines passed and how many were withheld.
"""
import json
import re
import sys

ID_PATTERNS = [r"(AD|PD)_\d{3}", r"OAS3\d+", r"\d{3}_S_\d{4}", r"PPMI\d+"]
MIN_COUNT = 10
WITHHELD = "[line withheld]"

F = r"-?\d+(?:\.\d+)?"                      # a statistic
SF = r"[+-]\d+(?:\.\d+)?"                   # a signed statistic
LIST = r"\[(?:-?\d+(?:\.\d+)?(?:, )?)*\]"   # a list of statistics
DIST = r"\{'values': " + LIST + r", 'probs': " + LIST + r"\}"
STEP_HEADER = r"\[STEP \d{1,2}\] [A-Za-z ,()&+\-/.']+"
CK = r"(?:pd_train40|ad_train|hc_all)"
HK = r"(?:all_gaps|gaps_up_to_pd_median)"

# Group names: n* = a count (masked under 10), p* = a percentage (masked when a count on the line
# is masked), s* = a share of the age values counted earlier (printed as "<10 values" when it stands
# for under 10 values), w* = a path (printed as [path]). Every other number is a statistic or a fixed label.
FORMATS = [
    # layout
    r"", r"[=#\-]{3,}",
    # status lines with no number, quote or bracket (prep_adni.py, prep_ppmi.py)
    r" *\[(?:OK|STOP|FLAG|WARNING)\] [^0-9'\"\[\]{}]*",
    # step 1: the two hash comparisons
    r"Ad_atrophy_ADNI(?:_early)?\.csv (?:MATCH|DIFFERENT)",
    # step 1: prep_adni.py counts
    r"\[STEP 4 setup\] Dates and covariates",
    r"\[STEP \d{1,2}\] Age/sex-adjusted w-scores \(fit on (?P<n1>\d+) control scans\)",
    r"  \[OK\] All 82 regions mapped to 82 distinct (?:ST )?columns",
    r"  Controls \(dx == \d+\): (?P<n1>\d+) scans, (?P<n2>\d+) subjects",
    r"  AD \(dx == \d+\): (?P<n1>\d+) scans \(direct: (?P<n2>\d+), forward-filled: (?P<n3>\d+)\)",
    r"\[DIAGNOSTICS\] \(window = \+/-\d+ days, after dropping incomplete rows\)",
    r"  AD patients with >=1 scan: (?P<n1>\d+)",
    r"  AD patients with 2\+ scans: (?P<n1>\d+)",
    r"  AD scans: direct = (?P<n1>\d+), forward-filled = (?P<n2>\d+)",
    r"\[STAGE-MATCHED COHORT\] window = \d+(?:\.\d+)? yr after first AD diagnosis",
    r"  MCI-labelled scans \(direct match only\): +(?P<n1>\d+)",
    r"  AD-labelled scans within the window: +(?P<n1>\d+) of (?P<n2>\d+) AD-labelled",
    r"  scans in both classes \(MCI and early-AD\): +(?P<n1>\d+)",
    r"  total scans selected: +(?P<n1>\d+)",
    r"\[STAGE-MATCHED FUNNEL\]",
    r"  1\. Scans retained: +(?P<n1>\d+)",
    r"     of which (?:MCI|early AD): +(?P<n1>\d+)",
    r"  2\. Patients with >=1 scan: +(?P<n1>\d+)",
    r"  3\. Patients with 2\+ timepoints \(usable by model\): +(?P<n1>\d+) \((?P<p1>[\d.]+)% of stage 2\)",
    r"  4\. Scans belonging to those patients: +(?P<n1>\d+)",
    r"  1\. Subjects in FSVER [\w .\-]+? imaging cohort: +(?P<n1>\d+)",
    r"  2\. Subjects ever AD-labeled: +(?P<n1>\d+) \((?P<p1>[\d.]+)% of stage 1\)",
    r"  4\. \.\.\.with 2\+ AD-labeled scans in the saved file: +(?P<n1>\d+) \((?P<p1>[\d.]+)% of stage 2\)",
    r"  Retention \(AD patients with 2\+ scans / AD patients with >=1 scan\):",
    r"    (?:OASIS-3|ADNI): +(?P<n1>\d+) / (?P<n2>\d+) = (?P<p1>[\d.]+)%",
    # step 2a: column fill (names only)
    r"column matches \(names only\):",
    r"  \w+ +NOT FOUND",
    r"  \w+ +[\w.\-()/ ]+? +in [\w.\- ]+\.csv(?:, [\w.\- ]+\.csv)*"
    r"(?:  \[warn\] appears in more than one file, prep_ppmi\.py needs it in exactly one)?",
    r"\[warn\] key '\w+' not found in PPMI_COLUMNS block, skipped",
    r"\[warn\] prep_oasis\.py not next to this file, copy it into the output folder yourself",
    r"\[note\] no cohort column found, so Participant_Status\.csv is probably not in that folder",
    r"\[stop\] cannot find (?P<w1>.+), put prep_ppmi\.py in the same folder as this file",
    r"\[stop\] not a folder: (?P<w1>.+)",
    r"\[stop\] --out must be a different file from --script",
    r"wrote (?P<w1>.+)",
    r"still placeholders: \w+(?:, \w+)*",
    r"all \d+ entries filled",
    r"keep this filled file out of any AI tool's folder",
    # step 2a: age precision
    r"\[AGE PRECISION\] group-level numbers only",
    r"  age_at_visit values: (?P<n1>\d+) \(missing or non-numeric: (?P<n2>\d+)\)",
    r"  share with a fractional part: (?P<s1>\d+(?:\.\d+)?%)",
    r"  distinct decimal places: \d+",
    r"    \d+ decimal places: (?P<s1>\d+(?:\.\d+)?% of values)",
    r"  gaps between consecutive visits, years \(n=(?P<n1>\d+)\): median " + F + r", quartiles " + F + r" to " + F,
    r"  gaps of zero or less: (?P<n1>\d+)",
    r"  no subject has two visits with an age, so no gaps",
    r"\[STOP\] No usable input directory\. Pass --input-dir\.",
    r"\[STOP\] PPMI_COLUMNS still holds placeholders for: \[(?:'\w+'(?:, )?)*\]",
    r"\[STOP\] No table carries patno, event_id and age_at_visit together\.",
    # step 2b: prep with controls
    r"\[STEP 7\] Age-at-scan- and sex-adjusted w-scores \(fit on (?P<n1>\d+) control scans\)",
    STEP_HEADER,
    r"  Control scans: (?P<n1>\d+) across (?P<n2>\d+) subjects",
    r"  \[STOP\] Fewer than \d+ control scans .*",
    r"  Control subjects with 2\+ scans and complete w-scores: (?P<n1>\d+) \(of (?P<n2>\d+) with 1\+\)",
    r"\[DIAGNOSTICS\] after dropping incomplete rows",
    r"  PD patients with >=1 scan: (?P<n1>\d+)",
    r"  PD patients with 2\+ scans: (?P<n1>\d+)",
    r"  PD patients with 3\+ scans: (?P<n1>\d+)",
    r"  Patients whose first PD-labelled scan is after t=0: (?P<n1>\d+) / (?P<n2>\d+)",
    r"  Region-timepoints with negative w-score \(MORE atrophy than controls\): (?P<n1>\d+) / (?P<n2>\d+) \((?P<p1>[\d.]+)%\)",
    r"  The two zero-share lines below describe ALL PD patients in the output file, before",
    r"  any split\. They are an input description; no model outcome is computed from them\.",
    r"  Region-timepoints at burden x = 0 \(w-score >= 0, no atrophy\): (?P<n1>\d+) / (?P<n2>\d+) \((?P<p1>[\d.]+)%\)",
    r"  Region-pairs at x = 0 in both of two consecutive scans: (?P<n1>\d+) / (?P<n2>\d+) \((?P<p1>[\d.]+)%\)",
    r"  Subject funnel:",
    r"    1\. Subjects with retained imaging: +(?P<n1>\d+)",
    r"    2\. Subjects ever PD-labelled: +(?P<n1>\d+) \((?P<p1>[\d.]+)% of stage 1\)",
    r" {2,4}3\. \.\.\.of which with 2\+ scans \(any label\): +(?P<n1>\d+) \((?P<p1>[\d.]+)% of stage 2\)",
    r"    4\. Patients with >=1 PD scan in the saved file: (?P<n1>\d+)",
    r"    5\. Patients with 2\+ PD scans in the saved file: (?P<n1>\d+) \((?P<p1>[\d.]+)% retention\)",
    r"  EXPECTED FINAL n \(what pipeline\.py will load, single-timepoint",
    r"  patients dropped on load\): (?P<n1>\d+) patients, (?P<n2>\d+) timepoints\.",
    r"\[SAVED\] (?P<w1>.+)",
    r"  (?P<n1>\d+) rows x \d+ columns",
    r"\[HC EXPORT\] (?P<w1>.+)",
    r"  (?P<n1>\d+) control scans from (?P<n2>\d+) controls with 2\+ scans",
    r"  \[MANIFEST\] (?P<w1>.+)",
    # step 5: pipeline preamble and train-only descriptors
    r"\[SEED\] torch=\d+, numpy=\d+",
    r"\[DEVICE\] \w+",
    r"\[DATA SOURCE\] [\w\-]+",
    r"\[L_norm\] eigenvalue range: \[" + F + r", " + F + r"\]",
    r"  \[(?:AD|PD)\] loaded (?P<n1>\d+) patients \((?P<n2>\d+) dropped for <2 timepoints\)",
    r"\[SHAPES\]",
    r"  AD patients: (?P<n1>\d+)  \(variable timepoints/regions=82 each\)",
    r"  PD patients: (?P<n1>\d+)",
    r"  Connectome W: \(82, 82\)",
    r"  L_norm: \(82, 82\)",
    re.escape("[TRAIN CHECKS] descriptors only: PD = first 40% of the permutation (train under 40/20/40 and 70/15/15), "
              "AD = its train split. No model fit, no PD test patient, no per-patient value."),
    r"  PD patients (?P<n1>\d+) \(train40 (?P<n2>\d+)\), AD patients (?P<n3>\d+) \(train (?P<n4>\d+)\)",
    r"  " + CK + r": fewer than \d+ patients, suppressed",
    r"  " + CK + r": scans " + DIST + r"; gaps \(0\.5 y bins\) " + DIST + r"; gap quantiles " + LIST,
    r"    zero share " + F + r"% \(both scans of a pair " + F + r"%\), at 1: " + F + r"%; mean \|dx\|/yr " + F + " " + LIST
    + r"; mean burden change/yr " + SF + r"; baseline mean x " + F,
    r"  healthy-control noise: no control file(?: \(synthetic run\))?",
    r"  healthy-control noise \(" + HK + r"\): fewer than \d+ controls or no pairs, suppressed",
    r"  healthy-control noise \(" + HK + r"\): (?P<n1>\d+) controls; sigma_w " + F + r" \(MAD\), " + F + r" \(SD\); sigma_x "
    + F + r"; mean dw " + SF,
    r"\[TRAIN CHECKS JSON\]",
]
COMPILED = [re.compile(f) for f in FORMATS]

JSON_COUNT_KEYS = {"pd_n_patients", "ad_n_patients", "n_patients", "n_intervals", "n_controls", "n_region_differences"}
JSON_KEYS = JSON_COUNT_KEYS | {
    "pd_train40", "ad_train", "hc_all", "hc_noise", "all_gaps", "gaps_up_to_pd_median", "suppressed",
    "scans", "gap_years", "values", "probs", "gap_quantiles_10_25_50_75_90", "follow_up_years_quantiles",
    "zero_share", "one_share", "zero_both_scans_share", "mean_abs_dx_per_year", "mean_abs_dx_per_year_quantiles",
    "mean_burden_change_per_year", "baseline_mean_x", "max_gap_years", "sigma_w_mad", "sigma_w_sd", "sigma_x_mad", "mean_dw"}


def scan(text):
    """(line number, pattern index) for every line that matches an id pattern."""
    hits = []
    for number, line in enumerate(text.splitlines(), 1):
        for index, pattern in enumerate(ID_PATTERNS):
            if re.search(pattern, line):
                hits.append((number, index))
    return hits


def has_id(line):
    return any(re.search(p, line) for p in ID_PATTERNS)


def mask_count(v):
    return "<10" if int(v) < MIN_COUNT else v


def format_line(line, state):
    """The approved form of one line, or None if no approved format matches."""
    for rx in COMPILED:
        m = rx.fullmatch(line)
        if not m:
            continue
        groups = m.groupdict()
        masked = any(k.startswith("n") and v is not None and int(v) < MIN_COUNT for k, v in groups.items())
        if "n1" in groups and line.startswith("  age_at_visit values:"):
            state["n_ages"] = int(groups["n1"])
        out, last = [], 0
        for name in sorted((k for k in groups if groups[k] is not None), key=m.start):
            v, (a, b) = groups[name], m.span(name)
            if name.startswith("n"):
                v = mask_count(v)
            elif name.startswith("p") and masked:
                v = "--"
            elif name.startswith("s"):
                n = state.get("n_ages")
                if n is None:
                    v = "[share withheld]"
                elif float(re.match(r"[\d.]+", v).group()) * n / 100 < MIN_COUNT:
                    v = "<10 values"
            elif name.startswith("w"):
                v = "[path]"
            out.append(line[last:a] + v)
            last = b
        return "".join(out) + line[last:]
    return None


def json_ok(obj):
    """True if obj holds only known descriptor keys and number, bool, null or list-of-number values."""
    if isinstance(obj, dict):
        return all(isinstance(k, str) and k in JSON_KEYS and json_ok(v) for k, v in obj.items())
    if isinstance(obj, list):
        return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in obj)
    return obj is None or isinstance(obj, (bool, int, float))


def json_mask(obj):
    if isinstance(obj, dict):
        return {k: ("<10" if k in JSON_COUNT_KEYS and isinstance(v, int) and v < MIN_COUNT else json_mask(v)) for k, v in obj.items()}
    return obj


def format_json(line):
    try:
        obj = json.loads(line)
    except ValueError:
        return None
    if not isinstance(obj, dict) or not json_ok(obj):
        return None
    return json.dumps(json_mask(obj), sort_keys=True)


EXC_LINE = re.compile(r"([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning|Iteration))(?:: ?(.*))?")
CHAIN = ("During handling of the above exception", "The above exception was the direct cause")


def traceback_line(lines, i):
    """Index after the traceback starting at lines[i], and its one-line summary."""
    j, last = i + 1, None
    while j < len(lines):
        s = lines[j]
        if s.startswith(CHAIN) or s.startswith("Traceback (most recent call last):") or s.strip() == "" or s[:1].isspace():
            j += 1
            continue
        m = EXC_LINE.fullmatch(s)
        if m:
            last = m
            k = j + 1
            while k < len(lines) and lines[k].strip() == "":
                k += 1
            if k < len(lines) and lines[k].startswith(CHAIN):
                j = k
                continue
            j += 1
        break
    if last is None:
        return j, "[traceback] [withheld]"
    msg = last.group(2) or ""
    if re.search(r"\d", msg) or has_id(msg) or len(msg) > 200:
        msg = "[message withheld]"
    return j, f"[traceback] {last.group(1)}" + (f": {msg}" if msg else "")


def filter_text(text):
    """(filtered lines, number passed, number withheld, whether any id pattern was seen)."""
    lines = text.splitlines()
    out, passed, withheld, state = [], 0, 0, {}
    saw_id = any(has_id(s) for s in lines)
    i = 0
    while i < len(lines):
        raw = lines[i].rstrip()
        if raw.startswith("Traceback (most recent call last):"):
            i, summary = traceback_line(lines, i)
            out.append(summary)
            withheld += 1
            continue
        res = format_json(raw) if raw.startswith("{") else format_line(raw, state)
        if res is None or has_id(res):
            out.append(WITHHELD)
            withheld += 1
        else:
            out.append(res)
            passed += 1
        i += 1
    return out, passed, withheld, saw_id


def self_test():
    """Fake lines only. Ids, single-patient values, a rare category, a traceback holding a data row."""
    cases = [
        ("PD patients with 3+ scans, id on the line", "  PD patients with 3+ scans: 12 PPMI3001", WITHHELD),
        ("bare patient id", "PPMI3001", WITHHELD),
        ("ADNI id", "subject 002_S_0295 skipped", WITHHELD),
        ("single patient row", "PPMI3001,1.25,-0.83,0.41,-1.20", WITHHELD),
        ("single patient value without id", "  patient age 67.3 at first scan", WITHHELD),
        ("single-patient extremes", "  Timepoints per patient: min=1, max=4, mean=2.8", WITHHELD),
        ("single-value range", "  W-score range: -3.640 - 1.910", WITHHELD),
        ("rare category, fill script", "  3: 'SWEDD': 2", WITHHELD),
        ("rare category, value counts", "  Observed values of the ON/OFF marker (counts): {'OFF': 55, 'ON': 2}", WITHHELD),
        ("small count masked", "  PD patients with 3+ scans: 2", "  PD patients with 3+ scans: <10"),
        ("count of 10 kept", "  PD patients with 3+ scans: 10", "  PD patients with 3+ scans: 10"),
        ("small count and its percentage", "  Region-pairs at x = 0 in both of two consecutive scans: 4 / 1804 (0.2%)",
         "  Region-pairs at x = 0 in both of two consecutive scans: <10 / 1804 (--%)"),
        ("large counts kept", "  Region-timepoints at burden x = 0 (w-score >= 0, no atrophy): 702 / 2788 (25.2%)",
         "  Region-timepoints at burden x = 0 (w-score >= 0, no atrophy): 702 / 2788 (25.2%)"),
        ("path withheld", "[HC EXPORT] C:\\Users\\x\\data\\real\\Hc_atrophy_PPMI.csv", "[HC EXPORT] [path]"),
        ("match line", "Ad_atrophy_ADNI_early.csv MATCH", "Ad_atrophy_ADNI_early.csv MATCH"),
        ("hc noise", "  healthy-control noise (all_gaps): 7 controls; sigma_w 0.0612 (MAD), 0.0700 (SD); sigma_x 0.0204; mean dw +0.0010",
         "  healthy-control noise (all_gaps): <10 controls; sigma_w 0.0612 (MAD), 0.0700 (SD); sigma_x 0.0204; mean dw +0.0010"),
    ]
    for label, line, want in cases:
        got, _, _, _ = filter_text(line)
        assert got == [want], f"{label}: got {got!r}, want {want!r}"
    # one fake line for every approved format of prep_adni.py, fill_ppmi_columns.py and --check-age-precision
    same = [
        "[STEP 4 setup] Dates and covariates", "[STEP 4] Age/sex-adjusted w-scores (fit on 812 control scans)",
        "  [OK] All 82 regions mapped to 82 distinct ST columns", "      [OK] RID confirmed as the join key",
        "  [STOP] Too few controls to fit a reliable adjusted w-score.",
        "  Controls (dx == 1): 812 scans, 301 subjects", "  AD (dx == 3): 640 scans (direct: 600, forward-filled: 40)",
        "[DIAGNOSTICS] (window = +/-90 days, after dropping incomplete rows)", "  AD patients with >=1 scan: 330",
        "  AD patients with 2+ scans: 244", "  AD scans: direct = 590, forward-filled = 38",
        "  Region-timepoints with negative w-score (MORE atrophy than controls): 40000 / 51000 (78.4%)",
        "[STAGE-MATCHED COHORT] window = 2.0 yr after first AD diagnosis", "  MCI-labelled scans (direct match only):     1500",
        "  AD-labelled scans within the window:        400 of 640 AD-labelled", "  scans in both classes (MCI and early-AD):   12",
        "  total scans selected:                       1888", "[STAGE-MATCHED FUNNEL]",
        "  1. Scans retained:                                 1850", "     of which MCI:                                   1450",
        "     of which early AD:                              400", "  2. Patients with >=1 scan:                         950",
        "  3. Patients with 2+ timepoints (usable by model):  884 (93.1% of stage 2)",
        "  4. Scans belonging to those patients:              1784", "[STEP 7] Subject funnel",
        "  1. Subjects in FSVER FreeSurfer 7.x imaging cohort:        2100",
        "  2. Subjects ever AD-labeled:                       420 (20.0% of stage 1)",
        "  3. ...of which with 2+ scans (any label):           380 (90.5% of stage 2)",
        "  4. ...with 2+ AD-labeled scans in the saved file:   244 (58.1% of stage 2)",
        "  Retention (AD patients with 2+ scans / AD patients with >=1 scan):", "    OASIS-3: 100 / 150 = 66.7%",
        "    ADNI:    244 / 330 = 73.9%", "[SAVED] [path]", "  330 rows x 84 columns", "  [MANIFEST] [path]",
        "column matches (names only):", "  patno                    PATNO          in Participant_Status_09Aug2026.csv",
        "  icv                      NOT FOUND", "still placeholders: icv", "all 14 entries filled",
        "keep this filled file out of any AI tool's folder",
        "[AGE PRECISION] group-level numbers only", "  age_at_visit values: 9420 (missing or non-numeric: 12)",
        "  share with a fractional part: 99.9%", "  distinct decimal places: 2", "    1 decimal places: 99.95% of values",
        "  gaps between consecutive visits, years (n=6100): median 1.000, quartiles 0.900 to 1.100",
        "  gaps of zero or less: 14", "  no subject has two visits with an age, so no gaps",
        "[STOP] No usable input directory. Pass --input-dir."]
    got, n_pass, n_held, _ = filter_text("\n".join(same))
    assert got == same and n_held == 0, [(a, b) for a, b in zip(same, got) if a != b]
    changed = [("wrote C:\\Users\\x\\SCRIPTS\\prep_ppmi_filled.py", "wrote [path]"),
               ("  AD patients with 2+ scans: 7", "  AD patients with 2+ scans: <10"),
               ("  Controls (dx == 1): 40 scans, 9 subjects", "  Controls (dx == 1): 40 scans, <10 subjects"),
               ("    ADNI:    8 / 330 = 2.4%", "    ADNI:    <10 / 330 = --%"),
               ("  0: 'PD': 1840", WITHHELD), ("  Timepoints per patient: min=1, max=9, mean=2.8", WITHHELD),
               ("  Observed values of the ON/OFF marker (counts): {'OFF': 55, 'ON': 38}", WITHHELD),
               ("  [STOP] Could not map 3 regions:", WITHHELD)]
    for line, want in changed:
        got, _, _, _ = filter_text(line)
        assert got == [want], (line, got)
    # the share of age values: under 10 values is masked once the total is known
    got, _, _, _ = filter_text("  age_at_visit values: 1000 (missing or non-numeric: 3)\n    3 decimal places: 0.2% of values\n"
                               "    1 decimal places: 99.8% of values")
    assert got == ["  age_at_visit values: 1000 (missing or non-numeric: <10)", "    3 decimal places: <10 values",
                   "    1 decimal places: 99.8% of values"], got
    tb = ("Traceback (most recent call last):\n  File \"prep_ppmi.py\", line 900, in main\n    row = PPMI3001,1.25,-0.83\n"
          "ValueError: could not convert string to float: '1.25,-0.83'")
    got, _, _, saw = filter_text(tb)
    assert got == ["[traceback] ValueError: [message withheld]"] and saw, got
    got, _, _, _ = filter_text("Traceback (most recent call last):\n  File \"x.py\", line 3, in <module>\n"
                               "AssertionError: Hc_atrophy_PPMI.csv not found -- run prep_ppmi.py first")
    assert got == ["[traceback] AssertionError: Hc_atrophy_PPMI.csv not found -- run prep_ppmi.py first"], got
    js = json.dumps({"pd_n_patients": 120, "hc_all": {"n_patients": 7, "suppressed": True}, "pd_train40": {"zero_share": 0.2}})
    got, _, _, _ = filter_text(js)
    assert json.loads(got[0])["hc_all"]["n_patients"] == "<10" and json.loads(got[0])["pd_n_patients"] == 120, got
    for bad in ({"patient_id": "PPMI3001"}, {"pd_train40": {"note": "free text"}}, {"pd_n_patients": "12"}):
        assert filter_text(json.dumps(bad))[0] == [WITHHELD], bad
    return f"{len(cases) + len(same) + len(changed) + 6} fake-line cases pass"


def main():
    if sys.argv[1:] == ["--self-test"]:
        print(f"[CHECK PASTE SELF-TEST] {self_test()}")
        return 0
    data = sys.stdin.buffer.read().decode("utf-8", errors="replace")
    out, passed, withheld, saw_id = filter_text(data)
    sys.stdout.write("\n".join(out) + "\n")
    sys.stdout.write(f"[check_paste] {passed} lines passed, {withheld} withheld"
                     + ("; an id pattern was seen and withheld" if saw_id else "") + "\n")
    return 1 if saw_id else 0


if __name__ == "__main__":
    sys.exit(main())
