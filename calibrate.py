"""Calibration study for the shared-rule criterion. Synthetic cohorts only; no patient file is read.

The Nov 4 rule (now the GATE) asks whether the frozen AD model forecasts PD better than persistence.
It cannot tell a shared rule from a different one: a PD cohort built with a different shape still
passes it. The shared-rule criterion compares clock_only (AD shape frozen, one PD speed) with pd_refit
(PD's own k and a) on PD test:

    G = I_refit - I_clock          E = I_clock / I_refit

This script chooses which statistic decides, its margin and the E floor, before any PD test result
exists, from how often each choice gives the right answer on simulated cohorts of PPMI size.

How a cohort is simulated (mirrors the real chain):
  1. AD side: AD-like cohorts are simulated under the true rule r, fitted with the registered
     fit_rates and frozen, so the AD fit's own bias from noise and clipping is included.
  2. PD side: each PD cohort follows r (shared), or a rule whose a/k is multiplied by m with the
     geometric mean of k and a held fixed (different shape, same overall rate), times a speed c.
  3. Observation: measurement noise is added first, then the burden is clipped to [0, 1], as in real
     preprocessing. Noise is given in w units and converted by x = clip(-w, 0, 3) / 3, so it is
     divided by 3.
  4. The cohort is split with the registered patient_split, c is fit on PD train with the AD rule
     frozen, k and a are refit on PD train, both are scored on PD test, and the gate, G and E are
     computed with the registered functions.

How the choice is made:
  - Set A cohorts choose; fresh set B cohorts (new seeds) confirm. A choice is never re-made on B.
  - E floor: the 95th percentile of I_refit on no-progression cohorts (c = 0), so E is only
    computed when the refit's gain exceeds what refitting pure noise produces.
  - The choice is made at the binding signal level only. There the eligible (statistic, margin) pairs
    have power >= 80% (shared verdict under a shared rule) and false-shared <= 5% (shared verdict under
    the existing a/k difference) on set A. The highest power wins; ties go to the higher rate of
    "useful but rule differs" under the mild a/k difference (set A cohorts of their own), then under
    the existing difference, then to G over E, then to the smaller margin (pick_pair). The order of
    the names never decides. The report lists the pairs still tied after the detection tie-breaks.
  - Weaker signal levels make no choice. They are a false-positive check with the chosen statistic and
    margin, on set B only: shared verdicts under the a/k difference and "differs" verdicts under a
    shared rule must each stay at or below 5%. At weak signal most cohorts stop at the gate (the Nov 4
    2% rule, unchanged), which the verdict counts show.
  - Signal criterion: every cohort also gets a simulated control cohort (the "hc" block, c = 0, no
    seeded burden). The size ratio (PD-train change per year over control change per year, both on
    the unclipped scale u = -w/3) on set-A no-progression cohorts sets r as its 95th percentile, so
    such a cohort passes the size test at most 5% of the time; the clipped-scale value is reported
    beside it. The direction test is the burden-slope CI. Verdicts then apply the signal check first.
  - Resuming: each cohort records a fingerprint of the settings that change its result (everything in
    the params file except the cohort counts, the margin grid, the criteria, the status and the note).
    A rerun with more cohorts reuses the cohorts already run, recomputes one of them first and stops
    if it differs. Results from an older params file are reused only when that file is given with
    --legacy-params and has the same fingerprint.
  - The choice is registered only if set B confirms both thresholds with at least min_confirm_n
    cohorts in each set-B cell, so a small trial run can never produce a usable margin. Otherwise the report says
    plainly that a cohort of this size cannot separate the rules.

Usage:
  python calibrate.py --params calibration_params.json --out <folder> --workers 8 --stage0
  python calibrate.py --params calibration_params.json --out <folder> --workers 8
  python calibrate.py --self-test
"""
import argparse
import contextlib
import hashlib
import io
import json
import math
import sys
import tempfile
import time
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPORT_NAME = "calibration_report.json"
LOG_NAME = "cohorts.jsonl"
SELF_TEST = False

_W = {}


def quiet_import():
    with contextlib.redirect_stdout(io.StringIO()):
        import pipeline as pl
        import transfer as tf
    return pl, tf


def file_sha256_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def code_hashes():
    return quiet_import()[1].code_sha256()


SIM_IGNORED = ("status", "note", "cohorts", "margin_grid", "criteria", "_stage0_n", "hc")


def hc_sha256(P):
    """Fingerprint of the control-cohort settings, which change only the signal records."""
    return hashlib.sha256(json.dumps(P.get("hc"), sort_keys=True).encode()).hexdigest()


def sim_sha256(P):
    """Fingerprint of the settings that change any one cohort's result (includes the fit epochs)."""
    core = {k: v for k, v in P.items() if k not in SIM_IGNORED}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def seed_of(*parts):
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def load_connectome(source):
    """Region order, seed lists and L_norm from config and the connectome file only (no patient file)."""
    pl, _ = quiet_import()
    gt = json.loads((pl.CONFIG_DIR / "ground_truth_params.json").read_text())
    order = gt["region_order"]
    path = pl.SYNTH_DIR / "synthetic_connectome.csv" if source == "synthetic" else pl.REAL_DIR / "connectome_82region.csv"
    df = pd.read_csv(path, index_col=0)
    assert list(df.columns) == order and list(df.index) == order, f"{path.name} region order differs from the config"
    W = df.values.astype(np.float64)
    assert W.shape == (82, 82) and np.allclose(W, W.T) and np.allclose(np.diag(W), 0) and (W.sum(1) > 0).all()
    di = np.diag(1.0 / np.sqrt(W.sum(1)))
    L = np.eye(82) - di @ W @ di
    e = np.linalg.eigvalsh(L)
    assert e.min() >= -1e-10 and e.max() <= 2 + 1e-10, "L_norm eigenvalues outside [0, 2]"
    seeds = {d: gt[d]["seeds"] for d in ("AD", "PD") if d in gt and "seeds" in gt[d]}
    return order, seeds, L


def rule_for(true_rule, m):
    """Rule with a/k multiplied by m and sqrt(k*a) unchanged (m = 1 is the true rule itself)."""
    s = math.sqrt(m)
    return {"k": true_rule["k"] / s, "a": true_rule["a"] * s}


def draw_times(rng, spec):
    n = int(rng.choice(spec["scans"]["values"], p=spec["scans"]["probs"]))
    gaps = rng.choice(spec["gap_years"]["values"], size=n - 1, p=spec["gap_years"]["probs"])
    return np.concatenate([[0.0], np.cumsum(gaps)]).astype(np.float64)


def simulate_cohort(rng, L, spec, rule, c, seed_idx, n):
    """One cohort: per-patient k, a jitter and speed spread, FKPP truth, noise in w units, then clip.

    Every random draw comes from rng before c is used, so the same rng seed gives the same patients
    for any c (common random numbers for tuning).
    """
    import torch
    from torchdiffeq import odeint
    times = [draw_times(rng, spec) for _ in range(n)]
    kk = np.maximum(1e-3, rule["k"] + spec.get("sigma_k", 0.0) * rng.randn(n))
    aa = np.maximum(1e-3, rule["a"] + spec.get("sigma_a", 0.0) * rng.randn(n))
    sp = np.exp(spec.get("speed_log_sd", 0.0) * rng.randn(n))
    x0 = np.zeros((n, 82))
    if spec.get("baseline_mean") is not None:
        x0 = np.maximum(0.0, spec["baseline_mean"] + spec.get("baseline_sd", 0.05) * rng.randn(n, 82))
    if spec.get("seeded", True):
        x0[:, seed_idx] = np.clip(0.3 + 0.05 * rng.randn(n, 1), 0.05, 0.6)
    x0 = np.clip(x0, 0.0, 1.0)
    grid = np.unique(np.concatenate(times))
    noise = [rng.randn(len(t), 82) for t in times]
    lt = torch.tensor(L, dtype=torch.float64)
    kt = torch.tensor(kk, dtype=torch.float64)[:, None]
    at = torch.tensor(aa, dtype=torch.float64)[:, None]
    ct = torch.tensor(c * sp, dtype=torch.float64)[:, None]
    f = lambda t, x: ct * (-kt * (x @ lt.T) + at * x * (1.0 - x))
    with torch.no_grad():
        traj = odeint(f, torch.tensor(x0, dtype=torch.float64), torch.tensor(grid, dtype=torch.float64),
                      method="dopri5", rtol=1e-8, atol=1e-10).numpy()
    sigma_x = spec["noise_sigma_w"] / 3.0
    out = []
    for i, t in enumerate(times):
        truth = traj[np.searchsorted(grid, t), i, :]
        out.append({"patient_id": f"SIM_{i}", "times": t, "values": np.clip(truth + sigma_x * noise[i], 0.0, 1.0),
                    "u": truth + sigma_x * noise[i]})
    return out


def descriptors(pts, L, rule, c):
    """Signal descriptors: I of the true rule over persistence, mean |dx| per year, zero share."""
    _, tf = quiet_import()
    pp = tf.per_patient(tf.evaluate(pts, L, rule["k"], rule["a"], c), len(pts))
    i_true = float((pp["hp"].sum() - pp["hm"].sum()) / pp["hp"].sum())
    dx = np.concatenate([(np.abs(np.diff(p["values"], axis=0)) / np.diff(p["times"])[:, None]).ravel() for p in pts])
    zero = float(np.mean(np.concatenate([p["values"].ravel() for p in pts]) == 0.0))
    return {"I_true": i_true, "mean_abs_dx_per_year": float(dx.mean()), "zero_share": zero}


def tune_level(L, spec, rule, seed_idx, level, pilot_n, pilot_seed):
    """Speed c for one signal level: given directly, or by bisection on a descriptor of a pilot cohort.

    The pilot cohort is synthetic and tuning uses no fit, so nothing here can see an outcome.
    """
    if "c" in level:
        c = float(level["c"])
    else:
        key = "I_true" if "target_I" in level else "mean_abs_dx_per_year"
        target = level.get("target_I", level.get("target_mean_abs_dx_per_year"))
        meas = lambda cc: descriptors(simulate_cohort(np.random.RandomState(pilot_seed), L, spec, rule, cc, seed_idx, pilot_n), L, rule, cc)[key]
        lo, hi = math.log(1e-3), math.log(20.0)
        if meas(math.exp(hi)) < target:
            lo = hi
        elif meas(math.exp(lo)) > target:
            hi = lo
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if meas(math.exp(mid)) < target else (lo, mid)
        c = math.exp(0.5 * (lo + hi))
    d = descriptors(simulate_cohort(np.random.RandomState(pilot_seed), L, spec, rule, c, seed_idx, pilot_n), L, rule, c)
    return dict(d, c=c, name=level["name"])


def _init(L, threads):
    import torch
    torch.set_num_threads(threads)
    _W["L"] = L
    _W["pl"], _W["tf"] = quiet_import()


def ad_replicate(task):
    """Simulate one AD-like cohort under the true rule, fit k and a on its train split, freeze them."""
    pl, tf, L = _W["pl"], _W["tf"], _W["L"]
    t0 = time.time()
    pts = simulate_cohort(np.random.RandomState(task["seed"]), L, task["spec"], task["rule"], task["c"], task["seed_idx"], task["spec"]["n_patients"])
    tr, _, _ = pl.patient_split(len(pts), fractions=tuple(task["ad_split"]))
    fit = tf.fit_rates(pts, L, tr, n_epochs=task["epochs"])
    return {"kind": "ad", "key": task["key"], "params_sha256": task["params_sha256"], "sim_sha256": task["sim_sha256"],
            "k": fit["k"], "a": fit["a"],
            "bound_hit": bool(min(fit["k"], fit["a"]) <= 1e-3 + 1e-12 or max(fit["k"], fit["a"]) >= 5.0 - 1e-12),
            "seconds": time.time() - t0}


def pd_cohort(task):
    """One PD cohort through the registered chain: split, c fit, k,a refit, scoring, gate, G and E."""
    pl, tf, L = _W["pl"], _W["tf"], _W["L"]
    t0 = time.time()
    pts = simulate_cohort(np.random.RandomState(task["seed"]), L, task["spec"], task["rule"], task["c"], task["seed_idx"], task["spec"]["n_patients"])
    tr, _, te = pl.patient_split(len(pts), fractions=tuple(task["split"]))
    k0, a0 = task["frozen"]
    clk = tf.fit_rates(pts, L, tr, k=k0, a=a0, c=1.0, free=("c",), n_epochs=task["epochs"])
    ref = tf.fit_rates(pts, L, tr, n_epochs=task["epochs"])
    test = [pts[i] for i in te]
    ppc = tf.per_patient(tf.evaluate(test, L, k0, a0, clk["c"]), len(test))
    ppr = tf.per_patient(tf.evaluate(test, L, ref["k"], ref["a"]), len(test))
    s = tf.summarize(ppc)
    gate = "suppressed" if s.get("suppressed") else tf.classify(s["improvement"], s["improvement_ci"][0])
    sh = tf.shared_stats(ppc, ppr, e_floor=0.0)
    rec = {"kind": "pd", "key": task["key"], "params_sha256": task["params_sha256"], "sim_sha256": task["sim_sha256"],
           "scenario": task["scenario"],
           "level": task["level"], "set": task["set"], "gate": gate, "c_fit": clk["c"], "k_refit": ref["k"], "a_refit": ref["a"],
           "bound_hit": bool(clk["c"] <= tf.C_MIN * (1 + 1e-9) or clk["c"] >= tf.C_MAX * (1 - 1e-9)
                             or min(ref["k"], ref["a"]) <= 1e-3 + 1e-12 or max(ref["k"], ref["a"]) >= 5.0 - 1e-12),
           "seconds": time.time() - t0}
    for key in ("I_clock", "I_clock_ci", "I_refit", "I_refit_ci", "G", "G_ci", "E", "E_ci"):
        rec[key] = sh.get(key)
    return rec


def signal_task(task):
    """The signal check on one cohort's PD train split against its own simulated control cohort."""
    pl, tf, L = _W["pl"], _W["tf"], _W["L"]
    t0 = time.time()
    pts = simulate_cohort(np.random.RandomState(task["seed"]), L, task["spec"], task["rule"], task["c"], task["seed_idx"], task["spec"]["n_patients"])
    tr, _, _ = pl.patient_split(len(pts), fractions=tuple(task["split"]))
    hc = task["hc_spec"]
    ctl = simulate_cohort(np.random.RandomState(seed_of(task["seed"], "hc")), L, hc, task["rule"], 0.0, task["seed_idx"], hc["n_controls"])
    st = tf.signal_test(pts, tr, ctl, r=None)
    med = st.get("median_gap")
    s_x, _ = tf.mean_abs_change_per_year(pts, tr, "values")
    f_x, _ = tf.mean_abs_change_per_year(ctl, range(len(ctl)), "values", max_gap=med)
    return {"kind": "signal", "key": task["key"], "params_sha256": task["params_sha256"], "sim_sha256": task["sim_sha256"],
            "hc_sha256": task["hc_sha256"], "size_run": st.get("size_run"), "size_ratio": st.get("size_ratio"),
            "size_ratio_clipped": (s_x / f_x) if f_x else None, "n_controls": st.get("n_controls"),
            "direction_ok": st.get("direction_ok"), "slope_ci": st.get("slope_ci"), "seconds": time.time() - t0}


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, mid - half), min(1.0, mid + half)]


def pick_pair(elig):
    """The (statistic, margin) row chosen among the eligible rows on set A, and the rows tied with it on
    every detection rate. Order: power, then "useful but rule differs" under the mild a/k difference,
    then under the existing difference, then G over E, then the smaller margin. Set B never chooses."""
    if not elig:
        return None, []
    det = lambda g: (-g["power_A"]["rate"], -(g["differs_mild_A"]["rate"] or 0.0), -(g["differs_A"]["rate"] or 0.0))
    pick = sorted(elig, key=lambda g: det(g) + (g["statistic"] != "G", g["margin"]))[0]
    return pick, [g for g in elig if det(g) == det(pick)]


def verdict_of(rec, stat, margin, floor, tf):
    if rec["gate"] == "suppressed":
        return "suppressed"
    e_ok = rec["E_ci"] is not None and rec["I_refit"] > floor and rec["I_refit_ci"][0] > floor
    view = {"G_ci": rec["G_ci"], "E_ci": rec["E_ci"] if e_ok else None, "E_computed": e_ok}
    return tf.verdict(rec["gate"], view, signal_ok=rec.get("signal_ok"), stat=stat, margin=margin)


def rate(recs, stat, margin, floor, tf, want):
    v = [verdict_of(r, stat, margin, floor, tf) for r in recs]
    k = sum(x == want for x in v)
    return {"k": k, "n": len(v), "rate": k / len(v) if v else None, "wilson95": wilson(k, len(v))}


def signal_calibration(P, recs, sig_recs, tf):
    """r from set-A no-progression cohorts on the unclipped scale; then each record gets signal_ok."""
    if not sig_recs:
        return None
    by_key = {r["key"].rsplit("|signal", 1)[0]: r for r in sig_recs}
    null = [by_key[r["key"]] for r in recs if r["scenario"] == "null" and r["set"] == "A" and r["key"] in by_key]
    ratios = [g["size_ratio"] for g in null if g["size_run"]]
    clipped = [g["size_ratio_clipped"] for g in null if g["size_ratio_clipped"] is not None]
    r = float(np.percentile(ratios, 95)) if ratios else None
    ok = lambda g: None if r is None or g is None else bool(g["direction_ok"] and (g["size_ratio"] >= r if g["size_run"] else True))
    for rec in recs:
        rec["signal_ok"] = ok(by_key.get(rec["key"]))
    cnt = lambda xs, f: {"k": sum(bool(f(x)) for x in xs), "n": len(xs), "rate": (sum(bool(f(x)) for x in xs) / len(xs)) if xs else None}
    return {"r": r, "rule": tf.SIGNAL_RULE, "n_controls_simulated": (P.get("hc") or {}).get("n_controls"),
            "r_if_clipped_scale": float(np.percentile(clipped, 95)) if clipped else None,
            "null_A": {"size_pass": cnt(null, lambda g: g["size_run"] and r is not None and g["size_ratio"] >= r),
                       "direction_pass": cnt(null, lambda g: g["direction_ok"]), "both_pass": cnt(null, ok)}}


def analyse(P, levels, frozen, recs, timing, hashes, params_sha, sig_recs=None):
    """Floor, rates for every statistic and margin, the choice on set A and its confirmation on set B."""
    _, tf = quiet_import()
    signal = signal_calibration(P, recs, sig_recs, tf)
    by = {}
    for r in recs:
        by.setdefault((r["scenario"], r["level"], r["set"]), []).append(r)
    null = by.get(("null", "none", "A"), [])
    floor = max(0.0, float(np.percentile([r["I_refit"] for r in null], 95))) if null else 0.0
    m_ex = P["scenarios"]["existing_multiplier"]
    m_mild = P["scenarios"]["mild_multiplier"]
    SH, DIF = "shared rule supported", "useful but rule differs"
    grids = {"G": P["margin_grid"]["G"], "E": P["margin_grid"]["E"]}
    out_levels = {}
    for lv in levels:
        name = lv["name"]
        same = {s: by.get(("same", name, s), []) for s in "AB"}
        ex = {s: by.get((f"diff_{m_ex}", name, s), []) for s in "AB"}
        mild = by.get((f"diff_{m_mild}", name, "B"), [])
        mild_A = by.get((f"diff_{m_mild}", name, "A"), [])
        grid = []
        for stat, margins in grids.items():
            for m in margins:
                grid.append({"statistic": stat, "margin": m,
                             "power_A": rate(same["A"], stat, m, floor, tf, SH), "false_shared_A": rate(ex["A"], stat, m, floor, tf, SH),
                             "differs_A": rate(ex["A"], stat, m, floor, tf, DIF), "differs_mild_A": rate(mild_A, stat, m, floor, tf, DIF),
                             "power_B": rate(same["B"], stat, m, floor, tf, SH), "false_shared_B": rate(ex["B"], stat, m, floor, tf, SH),
                             "differs_B": rate(ex["B"], stat, m, floor, tf, DIF),
                             "false_shared_mild_B": rate(mild, stat, m, floor, tf, SH), "differs_mild_B": rate(mild, stat, m, floor, tf, DIF)})
        ok = lambda r, lo=None, hi=None: r["rate"] is not None and (lo is None or r["rate"] >= lo) and (hi is None or r["rate"] <= hi)
        crit = P["criteria"]
        elig = [g for g in grid if ok(g["power_A"], lo=crit["power_min"]) and ok(g["false_shared_A"], hi=crit["false_shared_max"])] \
            if name == P["binding_level"] else []
        pick, tied = pick_pair(elig)
        confirmed = bool(pick and ok(pick["power_B"], lo=crit["power_min"]) and ok(pick["false_shared_B"], hi=crit["false_shared_max"])
                         and min(pick["power_B"]["n"], pick["false_shared_B"]["n"]) >= crit["min_confirm_n"])
        cells = {}
        for (sc, ln, st), rs in by.items():
            if ln == name or sc == "null":
                cells[f"{sc}|{ln}|{st}"] = {"n": len(rs), "mean_I_clock": float(np.mean([r["I_clock"] for r in rs])),
                                            "mean_I_refit": float(np.mean([r["I_refit"] for r in rs])), "mean_G": float(np.mean([r["G"] for r in rs])),
                                            "gate_transfer_rate": float(np.mean([r["gate"] == "transfer" for r in rs])),
                                            "signal_pass_rate": float(np.mean([bool(r.get("signal_ok")) for r in rs])) if signal else None,
                                            "bound_hit_rate": float(np.mean([r["bound_hit"] for r in rs]))}
        detect = []
        if pick:
            mults = sorted(set(P["scenarios"]["detect_multipliers"] + [m_mild, m_ex]))
            for m in mults:
                rs = by.get((f"diff_{m}", name, "B"), [])
                if rs:
                    detect.append({"multiplier": m, "differs_B": rate(rs, pick["statistic"], pick["margin"], floor, tf, DIF)})
        hit = [d["multiplier"] for d in detect if ok(d["differs_B"], lo=crit["power_min"])]
        out_levels[name] = {"level": lv, "grid": grid, "pick": {k: pick[k] for k in ("statistic", "margin")} if pick else None,
                            "pick_rates": pick, "tied_after_detection": [[g["statistic"], g["margin"]] for g in tied] if len(tied) > 1 else [],
                            "confirmed_on_B": confirmed, "cells": cells, "detect": detect,
                            "smallest_multiplier_detected_80": min(hit) if hit else None}
    ok = lambda r, hi: r["rate"] is not None and r["rate"] <= hi
    fmax = P["criteria"]["false_shared_max"]
    labels = list(tf.VERDICTS) + ["suppressed"]
    bpick = (out_levels.get(P["binding_level"]) or {}).get("pick")
    checks = []
    for name, lv in out_levels.items():
        if name == P["binding_level"]:
            lv["role"] = "binding: the statistic and margin are chosen here"
            continue
        lv["role"] = "false-positive check with the binding level's statistic and margin; no choice is made here"
        lv["check"] = None
        if bpick:
            st, mg = bpick["statistic"], bpick["margin"]
            rs = {k: by.get((sc, name, "B"), []) for k, sc in (("same", "same"), ("existing", f"diff_{m_ex}"), ("mild", f"diff_{m_mild}"))}
            dist = lambda xs: {lab: sum(verdict_of(r, st, mg, floor, tf) == lab for r in xs) for lab in labels}
            fs, fd = rate(rs["existing"], st, mg, floor, tf, SH), rate(rs["same"], st, mg, floor, tf, DIF)
            lv["check"] = {"statistic": st, "margin": mg, "false_shared_B": fs, "false_differs_B": fd,
                           "false_shared_mild_B": rate(rs["mild"], st, mg, floor, tf, SH),
                           "verdicts_B": {k: dist(v) for k, v in rs.items()}, "passed": ok(fs, fmax) and ok(fd, fmax)}
            checks.append(lv["check"]["passed"])
    bind = out_levels.get(P["binding_level"])
    chosen, claim = None, None
    if bind and bind["confirmed_on_B"]:
        pr = bind["pick_rates"]
        chosen = {"statistic": bind["pick"]["statistic"], "margin": bind["pick"]["margin"], "level": P["binding_level"]}
        m80 = bind["smallest_multiplier_detected_80"]
        claim = (f"'shared rule supported' means: no shape difference as large as a/k x{m_ex:g} was found, at a calibrated "
                 f"false-shared rate of {100 * pr['false_shared_B']['rate']:.1f}% (95% Wilson upper "
                 f"{100 * pr['false_shared_B']['wilson95'][1]:.1f}%). Smallest a/k difference detected 80% of the time: "
                 + (f"x{m80:g}." if m80 else "none of the simulated differences."))
    plain = None if chosen else (
        f"No statistic and margin met power >= {P['criteria']['power_min']:.0%} with false-shared <= "
        f"{P['criteria']['false_shared_max']:.0%} at the binding level '{P['binding_level']}' and was confirmed on set B. "
        f"A PD cohort of this size cannot separate the shared rule from an a/k x{m_ex:g} difference; the shared-rule "
        f"verdict would be inconclusive (interval) at best.")
    return {"version": 1, "status": P.get("status", "placeholder"), "written_utc": datetime.now(timezone.utc).isoformat(),
            "params": P, "params_sha256": params_sha, "code_sha256": hashes,
            "e_floor": floor, "e_floor_rule": "max(0, 95th percentile of I_refit on no-progression cohorts, set A)",
            "frozen_ad": frozen, "levels": out_levels, "binding_level": P["binding_level"], "chosen": chosen,
            "claim": claim, "plain_result": plain, "timing": timing, "signal": signal,
            "false_positive_check_passed": all(checks) if checks else None,
            "verdict_rules": tf.VERDICTS}


def write_report(rep, out):
    (out / REPORT_NAME).write_text(json.dumps(rep, indent=1))
    pc = lambda r: "n/a" if r["rate"] is None else f"{100 * r['rate']:.0f}% ({r['k']}/{r['n']})"
    L = [f"# Shared-rule calibration ({rep['status']})", "",
         f"- written {rep['written_utc']}; params sha256 {rep['params_sha256'][:16]}",
         f"- code sha256: " + ", ".join(f"{k} {v[:12]}" for k, v in rep["code_sha256"].items()),
         f"- E floor {rep['e_floor']:.4f} ({rep['e_floor_rule']})",
         f"- frozen AD k,a per replicate: " + ", ".join(f"({f['k']:.4f}, {f['a']:.4f})" for f in rep["frozen_ad"]),
         f"- binding level: {rep['binding_level']}; chosen: {json.dumps(rep['chosen'])}", ""]
    L += [rep["claim"] if rep["claim"] else f"**{rep['plain_result']}**", ""]
    sg = rep.get("signal")
    if sg:
        nA = sg["null_A"]
        L += [f"Signal criterion: r = {sg['r']} on the unclipped scale ({sg['n_controls_simulated']} simulated controls; "
              f"the clipped scale would give r = {sg['r_if_clipped_scale']}). No-progression cohorts, set A: size passes "
              f"{nA['size_pass']['k']}/{nA['size_pass']['n']}, direction passes {nA['direction_pass']['k']}/{nA['direction_pass']['n']}, "
              f"both {nA['both_pass']['k']}/{nA['both_pass']['n']}.", ""]
    L += [f"False-positive check at the weaker levels: {rep['false_positive_check_passed']}", ""]
    for name, lv in rep["levels"].items():
        d = lv["level"]
        L += [f"## Level {name}: c={d['c']:.4f}, I_true={100 * d['I_true']:+.2f}%, mean |dx|/yr={d['mean_abs_dx_per_year']:.4f}, zero share={100 * d['zero_share']:.1f}%", "",
              f"role: {lv['role']}", ""]
        if name != rep["binding_level"]:
            ck = lv["check"]
            if ck is None:
                L += ["no statistic was picked at the binding level, so there is nothing to check here", ""]
            else:
                L += [f"with {ck['statistic']} at margin {ck['margin']}: false-shared (a/k x{rep['params']['scenarios']['existing_multiplier']:g}) "
                      f"{pc(ck['false_shared_B'])}, false-differs (shared rule) {pc(ck['false_differs_B'])}, false-shared mild "
                      f"{pc(ck['false_shared_mild_B'])}; passed: {ck['passed']}", "",
                      "| scenario | " + " | ".join(ck["verdicts_B"]["same"]) + " |", "|---|" + "---|" * len(ck["verdicts_B"]["same"])]
                L += [f"| {sc} | " + " | ".join(str(v) for v in cnt.values()) + " |" for sc, cnt in ck["verdicts_B"].items()]
                L.append("")
            continue
        L += [f"pick on set A: {json.dumps(lv['pick'])}; confirmed on set B: {lv['confirmed_on_B']}; "
              f"smallest a/k multiplier detected 80%: {lv['smallest_multiplier_detected_80']}"
              + (f"; still tied after the detection tie-breaks, decided by G over E, then the smaller margin: {lv['tied_after_detection']}"
                 if lv.get("tied_after_detection") else ""), "",
              "| stat | margin | power A | false-shared A | differs A | differs mild A | power B | false-shared B | differs B | false-shared mild B | differs mild B |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for g in lv["grid"]:
            L.append(f"| {g['statistic']} | {g['margin']} | {pc(g['power_A'])} | {pc(g['false_shared_A'])} | {pc(g['differs_A'])} | {pc(g['differs_mild_A'])} | "
                     f"{pc(g['power_B'])} | {pc(g['false_shared_B'])} | {pc(g['differs_B'])} | {pc(g['false_shared_mild_B'])} | {pc(g['differs_mild_B'])} |")
        L += ["", "| cell | n | mean I_clock | mean I_refit | mean G | gate transfer | signal pass | bound hits |", "|---|---|---|---|---|---|---|---|"]
        for cell, c in sorted(lv["cells"].items()):
            sp = "" if c.get("signal_pass_rate") is None else f"{100 * c['signal_pass_rate']:.0f}%"
            L.append(f"| {cell} | {c['n']} | {100 * c['mean_I_clock']:+.2f}% | {100 * c['mean_I_refit']:+.2f}% | {c['mean_G']:+.4f} | "
                     f"{100 * c['gate_transfer_rate']:.0f}% | {sp} | {100 * c['bound_hit_rate']:.0f}% |")
        if lv["detect"]:
            L += ["", "detection (useful but rule differs, set B, chosen statistic and margin): "
                  + ", ".join(f"x{d['multiplier']:g} {pc(d['differs_B'])}" for d in lv["detect"])]
        L.append("")
    t = rep["timing"]
    L += [f"timing: {t['pd_cohorts']} PD cohorts, mean {t['pd_seconds_mean']:.1f} s each on {t['workers']} workers; wall {t['wall_hours']:.2f} h"]
    (out / "calibration_report.md").write_text("\n".join(L) + "\n")


def build_tasks(P, levels, frozen, params_sha, seed_idx_pd, stage0=False):
    true = P["true_rule"]
    m_ex, m_mild = P["scenarios"]["existing_multiplier"], P["scenarios"]["mild_multiplier"]
    nA, nB = P["cohorts"]["A"], P["cohorts"]["B"]
    common = {"spec": P["pd"], "seed_idx": seed_idx_pd, "split": P["split"], "epochs": P["_epochs"], "params_sha256": params_sha,
              "sim_sha256": sim_sha256(P)}
    cells = [("null", "none", 1.0, 0.0, "A", P["cohorts"]["null_A"])]
    for lv in levels:
        sets = (("A", nA), ("B", nB)) if lv["name"] == P["binding_level"] else (("B", P["cohorts"]["check_B"]),)
        for s, n in sets:
            cells.append(("same", lv["name"], 1.0, lv["c"], s, n))
            cells.append((f"diff_{m_ex}", lv["name"], m_ex, lv["c"], s, n))
        cells.append((f"diff_{m_mild}", lv["name"], m_mild, lv["c"], "B", P["cohorts"]["mild_B"]))
        if lv["name"] == P["binding_level"]:
            cells.append((f"diff_{m_mild}", lv["name"], m_mild, lv["c"], "A", P["cohorts"]["mild_A"]))
    bind = next((lv for lv in levels if lv["name"] == P["binding_level"]), None)
    if bind:
        for m in P["scenarios"]["detect_multipliers"]:
            if m not in (m_ex, m_mild):
                cells.append((f"diff_{m}", bind["name"], m, bind["c"], "B", P["cohorts"]["detect_B"]))
    if stage0:
        lv = bind or levels[0]
        cells = [("same", lv["name"], 1.0, lv["c"], "stage0", P["_stage0_n"])]
    tasks = []
    for sc, ln, m, c, st, n in cells:
        for rep in range(n):
            key = f"{sc}|{ln}|{st}|{rep}"
            tasks.append(dict(common, key=key, scenario=sc, level=ln, set=st, rule=rule_for(true, m), c=c,
                              seed=seed_of(P["seed"], key), frozen=frozen[rep % len(frozen)]))
    return tasks


def run(params_path, out, workers, stage0=False, overrides=None, legacy_params=None):
    P = json.loads(Path(params_path).read_text())
    if "_epochs" in P or "_stage0_n" in P:
        sys.exit("[STOP] _epochs and _stage0_n are internal; the params file may not set them")
    params_sha = file_sha256_lf(params_path)
    pl, tf = quiet_import()
    P["_epochs"] = (overrides or {}).get("epochs", tf.EPOCHS)
    P["_stage0_n"] = max(workers, 2)
    if P["_epochs"] != tf.EPOCHS and not SELF_TEST:
        sys.exit("[STOP] calibration must use the registered epochs")
    sim = sim_sha256(P)
    hsha = hc_sha256(P)
    legacy = None
    if legacy_params is not None:
        LP = json.loads(Path(legacy_params).read_text())
        LP["_epochs"] = P["_epochs"]
        legacy = file_sha256_lf(legacy_params)
        if sim_sha256(LP) != sim:
            sys.exit("[STOP] --legacy-params differs from --params in a setting that changes cohort results")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hashes = code_hashes()
    order, seeds, L = load_connectome(P["connectome"])
    idx = lambda names: [order.index(r) for r in names]
    seed_ad = idx(P["ad"].get("seeds") or seeds["AD"])
    seed_pd = idx(P["pd"].get("seeds") or seeds["PD"])
    print(f"[CALIBRATE] params {Path(params_path).name} sha {params_sha[:12]} | connectome {P['connectome']} | "
          f"workers {workers} | epochs {P['_epochs']} | status {P.get('status')}")
    t_wall = time.time()
    true = P["true_rule"]
    levels = [tune_level(L, P["pd"], true, seed_pd, lv, P["pilot_n"], seed_of(P["seed"], "pilot", lv["name"])) for lv in P["levels"]]
    for lv in levels:
        print(f"  level {lv['name']}: c={lv['c']:.4f} I_true={100 * lv['I_true']:+.2f}% mean|dx|/yr={lv['mean_abs_dx_per_year']:.4f} zero share={100 * lv['zero_share']:.1f}%")
    log = out / LOG_NAME
    done = {}
    if log.exists() and not stage0:
        for line in log.read_text().splitlines():
            r = json.loads(line)
            same = r["params_sha256"] == params_sha or r.get("sim_sha256") == sim \
                or (legacy is not None and "sim_sha256" not in r and r["params_sha256"] == legacy)
            if not same:
                sys.exit(f"[STOP] {log} holds results from params that change cohort results; use a new --out folder")
            if r.get("kind") == "signal" and r.get("hc_sha256") != hsha:
                sys.exit(f"[STOP] {log} holds signal records from a different hc block; use a new --out folder")
            done[r["key"]] = r
    ctx = get_context("spawn")
    with ctx.Pool(workers, initializer=_init, initargs=(L, 1)) as pool:
        ad_tasks = [{"key": f"AD|{j}", "seed": seed_of(P["seed"], "AD", j), "spec": P["ad"], "rule": true, "c": P["ad"].get("c", 1.0),
                     "seed_idx": seed_ad, "ad_split": tf.SPLIT_FRACTIONS["ad"], "epochs": P["_epochs"], "params_sha256": params_sha,
                     "sim_sha256": sim}
                    for j in range(1 if stage0 else P["n_ad_replicates"])]
        t0 = time.time()
        todo = [t for t in ad_tasks if t["key"] not in done]
        for r in pool.imap_unordered(ad_replicate, todo):
            done[r["key"]] = r
            if not stage0:
                with log.open("a") as f:
                    f.write(json.dumps(r) + "\n")
            print(f"  AD replicate {r['key']}: k={r['k']:.4f} a={r['a']:.4f} ({r['seconds']:.0f} s)", flush=True)
        ad_sec = time.time() - t0
        frozen = [(done[t["key"]]["k"], done[t["key"]]["a"]) for t in ad_tasks]
        tasks = build_tasks(P, levels, frozen, params_sha, seed_pd, stage0)
        todo = [t for t in tasks if t["key"] not in done]
        reused = sorted(t["key"] for t in tasks if t["key"] in done)
        print(f"[CALIBRATE] {len(tasks)} PD cohorts ({len(reused)} already done)", flush=True)
        reuse_check = None
        if reused and not stage0:
            t = next(t for t in tasks if t["key"] == reused[0])
            again, old = pool.apply(pd_cohort, (t,)), done[reused[0]]
            fields = ("gate", "c_fit", "k_refit", "a_refit", "I_clock", "I_refit", "G", "G_ci", "E_ci")
            diff = [f for f in fields if again.get(f) != old.get(f)]
            if diff:
                sys.exit(f"[STOP] reused cohort {reused[0]} recomputes differently ({', '.join(diff)}); use a new --out folder")
            reuse_check = reused[0]
            print(f"[CALIBRATE] reused cohort {reused[0]} recomputed identically", flush=True)
        t0, secs = time.time(), []
        for j, r in enumerate(pool.imap_unordered(pd_cohort, todo), 1):
            done[r["key"]] = r
            secs.append(r["seconds"])
            if not stage0:
                with log.open("a") as f:
                    f.write(json.dumps(r) + "\n")
            if j % 10 == 0 or j == len(todo):
                el = time.time() - t0
                print(f"  {j}/{len(todo)} cohorts, {el / 60:.1f} min, about {el / j * (len(todo) - j) / 60:.0f} min left", flush=True)
        sig_tasks = [] if stage0 or not P.get("hc") else [dict(t, key=t["key"] + "|signal", hc_spec=P["hc"], hc_sha256=hsha) for t in tasks]
        sig_todo = [t for t in sig_tasks if t["key"] not in done]
        if sig_tasks:
            print(f"[CALIBRATE] {len(sig_tasks)} signal checks ({len(sig_tasks) - len(sig_todo)} already done)", flush=True)
        for r in pool.imap_unordered(signal_task, sig_todo, chunksize=8):
            done[r["key"]] = r
            with log.open("a") as f:
                f.write(json.dumps(r) + "\n")
    if stage0:
        full = build_tasks(P, levels, frozen, params_sha, seed_pd)
        per = float(np.mean(secs))
        hours = (P["n_ad_replicates"] * ad_sec / max(1, min(workers, P["n_ad_replicates"])) + len(full) * per / workers) / 3600
        print(f"\n[STAGE 0] AD fit {ad_sec:.0f} s; PD cohort {per:.0f} s each with {workers} running at once")
        print(f"[STAGE 0] full grid: {P['n_ad_replicates']} AD replicates + {len(full)} PD cohorts -> about {hours:.1f} h on {workers} workers")
        return {"ad_seconds": ad_sec, "pd_seconds": per, "full_cohorts": len(full), "projected_hours": hours}
    recs = [done[t["key"]] for t in tasks]
    timing = {"pd_cohorts": len(recs), "pd_seconds_mean": float(np.mean([r["seconds"] for r in recs])), "workers": workers,
              "wall_hours": (time.time() - t_wall) / 3600, "reused_cohorts": len(reused), "reuse_check": reuse_check}
    sig_recs = [done[t["key"]] for t in sig_tasks]
    rep = analyse(P, levels, [{"k": k, "a": a} for k, a in frozen], recs, timing, hashes, params_sha, sig_recs)
    write_report(rep, out)
    print(f"\n[CALIBRATE] wrote {out / REPORT_NAME} and calibration_report.md")
    print(f"  chosen: {json.dumps(rep['chosen'])}; E floor {rep['e_floor']:.4f}")
    print(f"  {rep['claim'] or rep['plain_result']}")
    return rep


def self_test():
    """Tiny grid (2 cohorts per cell, 10 fit epochs): the machinery runs, rates are valid, the report
    records the code hashes, a recomputed cohort matches its stored record, and no id-like text appears."""
    global SELF_TEST
    SELF_TEST = True
    from check_paste import scan
    P = json.loads((HERE / "calibration_params.json").read_text())
    P.update(status="self-test", pilot_n=40, n_ad_replicates=1,
             cohorts={"A": 2, "B": 2, "null_A": 2, "mild_B": 2, "mild_A": 2, "detect_B": 0, "check_B": 2},
             levels=[{"name": "strong", "c": 1.0}, {"name": "weak", "c": 0.1}], binding_level="strong")
    P["hc"] = dict(P["hc"], n_controls=30)
    P["pd"] = dict(P["pd"], n_patients=70)
    P["ad"] = dict(P["ad"], n_patients=70)
    with tempfile.TemporaryDirectory() as tmp:
        pp = Path(tmp) / "params.json"
        pp.write_text(json.dumps(P))
        with contextlib.redirect_stdout(io.StringIO()):
            rep = run(pp, Path(tmp) / "out", workers=2, overrides={"epochs": 10})
        assert rep["code_sha256"] == code_hashes(), "report code hashes do not match the files"
        lv = rep["levels"]["strong"]
        n_cells = 1 + 2 * 2 + 2
        assert sum(c["n"] for c in lv["cells"].values()) == 2 * n_cells, "wrong number of cohorts"
        for g in lv["grid"]:
            for key in ("power_A", "false_shared_A", "differs_A", "differs_mild_A", "power_B", "false_shared_B", "differs_B"):
                assert 0.0 <= g[key]["rate"] <= 1.0, f"rate outside [0, 1]: {key}"
        assert rep["e_floor"] >= 0.0 and (rep["chosen"] is None) == (rep["plain_result"] is not None)
        assert rep["chosen"] is None, "a 2-cohort grid produced a registrable choice; min_confirm_n is not enforced"
        sg = rep["signal"]
        assert sg is not None and sg["r"] is not None and sg["null_A"]["both_pass"]["n"] == 2, "no signal calibration"
        weak = rep["levels"]["weak"]
        assert weak["pick"] is None and weak["role"].startswith("false-positive check"), "a weak level made its own choice"
        assert sum(c["n"] for k, c in weak["cells"].items() if k.endswith("|weak|A")) == 0, "a weak level ran set-A cohorts"
        if weak["check"] is not None:
            assert all(0.0 <= weak["check"][k]["rate"] <= 1.0 for k in ("false_shared_B", "false_differs_B", "false_shared_mild_B"))
        lines = [json.loads(x) for x in (Path(tmp) / "out" / LOG_NAME).read_text().splitlines()]
        rec = next(r for r in lines if r["key"] == "same|strong|A|0")
        frozen = [(r["k"], r["a"]) for r in lines if r["kind"] == "ad"]
        pl, tf = quiet_import()
        order, seeds, L = load_connectome(P["connectome"])
        _init(L, 1)
        levels = [{"name": "strong", "c": 1.0}, {"name": "weak", "c": 0.1}]
        P2 = dict(P, _epochs=10, _stage0_n=2)
        task = next(t for t in build_tasks(P2, levels, frozen, rec["params_sha256"], [order.index(r) for r in seeds["PD"]]) if t["key"] == rec["key"])
        again = pd_cohort(task)
        assert again["G"] == rec["G"] and again["gate"] == rec["gate"], "a recomputed cohort differs from its stored record"
        P3 = dict(P, cohorts=dict(P["cohorts"], mild_A=3), margin_grid={"G": [0.02], "E": [0.9]}, status="self-test more")
        pp.write_text(json.dumps(P3))
        with contextlib.redirect_stdout(io.StringIO()):
            rep3 = run(pp, Path(tmp) / "out", workers=2, overrides={"epochs": 10})
        assert rep3["timing"]["reused_cohorts"] == rep["timing"]["pd_cohorts"] and rep3["timing"]["reuse_check"], "more cohorts did not reuse the old ones"
        assert rep3["timing"]["pd_cohorts"] == rep["timing"]["pd_cohorts"] + 1, "the extra cohort was not run"
        pp.write_text(json.dumps(dict(P3, hc=dict(P3["hc"], noise_sigma_w=0.1))))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                run(pp, Path(tmp) / "out", workers=2, overrides={"epochs": 10})
            raise AssertionError("signal records reused after the hc block changed")
        except SystemExit as e:
            assert "different hc block" in str(e), e
        pp.write_text(json.dumps(dict(P3, split=[0.6, 0.2])))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                run(pp, Path(tmp) / "out", workers=2, overrides={"epochs": 10})
            raise AssertionError("cohorts reused after a setting that changes results")
        except SystemExit as e:
            assert "change cohort results" in str(e), e
        text = (Path(tmp) / "out" / "calibration_report.md").read_text() + (Path(tmp) / "out" / REPORT_NAME).read_text()
        assert not scan(text), "id-like text in the calibration report"
    return (f"tiny grid ran, rates valid, code hashes recorded, a cohort reproduces, no choice from a tiny grid, "
            f"the weak level only checks (set B, no choice), more cohorts reuse the old ones, changed settings refuse reuse, signal r calibrated (a changed hc block refuses reuse), no ids in the report")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Shared-rule calibration (synthetic cohorts only)")
    ap.add_argument("--params", default=str(HERE / "calibration_params.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stage0", action="store_true", help="time one AD fit and a few PD cohorts, print the full-grid estimate, write nothing")
    ap.add_argument("--legacy-params", default=None, help="the params file that made the cohorts in --out before fingerprints were recorded")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        print("[CALIBRATE SELF-TEST]", self_test())
        raise SystemExit(0)
    pl, _ = quiet_import()
    out = Path(a.out) if a.out else pl.BASE_DIR / "results" / "calibration"
    run(a.params, out, a.workers, stage0=a.stage0, legacy_params=a.legacy_params)
