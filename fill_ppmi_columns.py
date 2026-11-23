import argparse
import ast
import csv
import re
import shutil
import string
import sys
from collections import Counter
from pathlib import Path

wanted = {
    "patno": ["PATNO"],
    "event_id": ["EVENT_ID"],
    "age_at_visit": ["AGE_AT_VISIT"],
    "sex": ["SEX"],
    "clinical_diag_label": ["NEWDIAG"],
    "primary_diag_label": ["PRIMDIAG"],
    "pd_history_marker_col": ["PDDXDT"],
    "updrs_state": ["PDSTATE"],
    "updrs_nhy": ["NHY"],
    "cohort_col": ["COHORT"],
    "icv": ["ICV", "ETIV", "ESTIMATEDTOTALINTRACRANIALVOL"],
}
shared_ok = {"patno", "event_id"}

def read_header(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return next(csv.reader(f), [])

def find_columns(data_dir):
    headers = {}
    for p in sorted(Path(data_dir).glob("*.csv")):
        headers[p] = read_header(p)
    found = {}
    for key, names in wanted.items():
        hits = []
        for p, cols in headers.items():
            lower = {c.lower(): c for c in cols}
            for n in names:
                if n.lower() in lower:
                    hits.append((p, lower[n.lower()]))
        found[key] = hits
    return found

def cohort_values(path, col):
    counts = Counter()
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            counts[(row.get(col) or "").strip()] += 1
    return counts

def pick_hc_value(counts):
    items = [(v, n) for v, n in counts.items() if v]
    print("\ncohort categories in that column (label: number of rows):")
    for i, (v, n) in enumerate(sorted(items, key=lambda x: -x[1])):
        print(f"  {i}: {v!r}: {n}")
    guess = [v for v, _ in items if re.search(r"control|healthy|\bhc\b", v, re.I)]
    if len(guess) == 1:
        ans = input(f"healthy control value looks like {guess[0]!r}. press enter to accept, or type the exact value: ").strip()
        return ans or guess[0]
    return input("type the exact value that means healthy control: ").strip()

def quote(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'

def fill_block(src, values):
    start = src.index("PPMI_COLUMNS = {")
    end = src.index("\n}", start) + 2
    block = src[start:end]
    for key, val in values.items():
        pat = re.compile(r'(\n\s*"%s":\s*)"[^"]*"' % re.escape(key))
        if not pat.search(block):
            print(f"[warn] key {key!r} not found in PPMI_COLUMNS block, skipped")
            continue
        block = pat.sub(lambda m: m.group(1) + quote(val), block, count=1)
    return src[:start] + block + src[end:]

def find_data_dir():
    roots = [Path.home()] + [Path(f"{d}:/") for d in string.ascii_uppercase if Path(f"{d}:/").exists() and d != "C"]
    for root in roots:
        print(f"searching {root} for the PPMI csv files...")
        for p in root.rglob("FS7_APARC_CTH*.csv"):
            return p.parent
    return None

def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--script", default=str(here / "prep_ppmi.py"))
    ap.add_argument("--out", default=str(Path.home() / "Documents" / "ppmi_run" / "prep_ppmi_filled.py"))
    a = ap.parse_args()
    if not Path(a.script).is_file():
        print(f"[stop] cannot find {a.script}, put prep_ppmi.py in the same folder as this file")
        return 1
    if a.data_dir is None:
        found_dir = find_data_dir()
        if found_dir is None:
            a.data_dir = input("could not find them, paste the full path of the folder holding the PPMI csv files: ").strip().strip('"')
        else:
            a.data_dir = str(found_dir)
            print(f"using data folder: {a.data_dir}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    oasis = here / "prep_oasis.py"
    if oasis.is_file():
        shutil.copy(oasis, Path(a.out).parent / "prep_oasis.py")
    else:
        print("[warn] prep_oasis.py not next to this file, copy it into the output folder yourself")
    if Path(a.out).resolve() == Path(a.script).resolve():
        print("[stop] --out must be a different file from --script")
        return 1
    if not Path(a.data_dir).is_dir():
        print(f"[stop] not a folder: {a.data_dir}")
        return 1
    found = find_columns(a.data_dir)
    values, missing = {}, []
    print("column matches (names only):")
    for key, hits in found.items():
        if not hits:
            missing.append(key)
            print(f"  {key:<24} NOT FOUND")
            continue
        files = sorted({h[0].name for h in hits})
        values[key] = hits[0][1]
        note = ""
        if key not in shared_ok and len(files) > 1:
            note = "  [warn] appears in more than one file, prep_ppmi.py needs it in exactly one"
        print(f"  {key:<24} {hits[0][1]:<14} in {', '.join(files)}{note}")
    if found["cohort_col"]:
        path, col = found["cohort_col"][0]
        hc = pick_hc_value(cohort_values(path, col))
        if hc:
            values["hc_cohort_value"] = hc
        else:
            missing.append("hc_cohort_value")
    else:
        missing.append("hc_cohort_value")
        print("\n[note] no cohort column found, so Participant_Status.csv is probably not in that folder")
    with open(a.script, newline="", encoding="utf-8") as f:
        src = f.read()
    out = fill_block(src, values)
    try:
        ast.parse(out)
    except SyntaxError as e:
        print(f"[stop] result does not parse, nothing written: {e}")
        return 1
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        f.write(out)
    print(f"\nwrote {a.out}")
    if missing:
        print("still placeholders:", ", ".join(missing))
    else:
        print(f"all {len(wanted) + 1} entries filled")
    print("keep this filled file out of any AI tool's folder")
    return 0

if __name__ == "__main__":
    sys.exit(main())
