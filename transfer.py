import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import huber_loss
from torchdiffeq import odeint
import pipeline as pl

C_MIN = 0.05
C_MAX = 20.0
EPOCHS = 500
REFIT_EPOCHS = 150
BOOT_B = 2000
BOOT_SEED = 42
NULL_SEED = 42
CI_LEVEL = 0.95
MIN_CELL = 10
NOISE_SIGMA = 0.02
FORECAST_SCANS = 2
SPLIT_FRACTIONS = {"ad": (0.70, 0.15), "pd": (0.70, 0.15)}
LAM_GRID = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
SWAPS_PER_EDGE = 10
PRIMARY = "clock_only"
PPMI_PD_NAME = "Pd_atrophy_PPMI.csv"
HC_PPMI_NAME = "Hc_atrophy_PPMI.csv"
PD_FILES = {"ppmi": PPMI_PD_NAME, "ppmi-hc": HC_PPMI_NAME}
PD_LABELS = {"ppmi": "PPMI PD", "ppmi-hc": "PPMI healthy controls (negative control)"}
MANIFEST_FILES = {"adni": "Ad_atrophy_ADNI.csv", "adni-early": "Ad_atrophy_ADNI_early.csv", "ppmi": PPMI_PD_NAME, "ppmi-hc": HC_PPMI_NAME}
STATS = ("hm", "hp", "n", "nr", "sp", "so", "spp", "soo", "spo")
COMPARISONS = [
    "clock_only vs persistence on PD test (primary)",
    "zero_shot vs persistence on PD test",
    "zero_shot vs persistence on all PD",
    "patient_clock (restarted from the last observed scan) vs that scan carried forward, PD test forecast subset",
    "clock_only on the same restarted forecast subset vs that scan carried forward",
    "pd_refit vs persistence on PD test (upper bound)",
    "ndm_zero_shot and ndm_clock vs persistence on PD test (NDM: AD k fit with a = 0; ndm_clock also fits its own c on PD train)",
    "clock_only minus ndm_clock on PD test (paired, same resamples): what the growth term adds to the frozen AD rule",
    "real connectome vs degree/strength-preserving shuffled nulls, each with its own AD k,a refit",
    "a/k ratio AD vs PD (train splits, bootstrap refits)",
]
RULE = {
    "transfer": "point improvement >= margin and CI lower bound > 0",
    "partial": "point improvement > 0 and CI lower bound > 0 but improvement < margin",
    "none": "CI includes 0 or lies below it",
}
CLINICAL_SPEC = {
    "summary": "N=2 primary, N=3 sensitivity, primary model without slope",
    "early_scans_primary": 2,
    "early_scans_sensitivity": 3,
    "primary_model": "delta_clinical ~ log_c + age + sex + baseline_burden + baseline_clinical + followup_years",
    "primary_report": "log_c coefficient and partial R2, bootstrap CIs",
    "secondary_model": "delta_clinical ~ burden_slope + age + sex + baseline_burden + baseline_clinical + followup_years, then + log_c",
    "secondary_report": "delta R2 of adding log_c, bootstrap CI and nested F test",
    "bootstrap_b": 2000,
    "cross_fit_folds": 5,
}
VERDICTS = {
    "inconclusive (signal)": "the signal check fails; checked first, so it overrides the gate",
    "no transfer": "gate label none",
    "partial transfer": "gate label partial; G and E are reported descriptively, no shared-rule verdict",
    "shared rule supported": "gate label transfer, and the shared-rule interval lies entirely on the shared side of the margin",
    "useful but rule differs": "gate label transfer, and the shared-rule interval lies entirely on the refit-is-better side",
    "inconclusive (interval)": "gate label transfer, and the interval touches or straddles the margin, or, with E as the statistic, "
                               "E is withheld because I_refit or its CI lower bound is at or below the E floor",
}
NOT_REGISTERED = "transfer (shared-rule criterion not registered)"
SIGNAL_RULE = {
    "size": "PD-train mean |du| per year >= r x the same statistic on healthy controls, on the UNCLIPPED scale u = -w / 3, "
            "using control intervals no longer than the PD-train median interval",
    "size_scale": "unclipped u = -w / Z_CAP for PD and controls, so regions held at 0 by the clip do not shrink the control noise floor",
    "direction": "PD-train mean per-patient burden slope (sum of x over regions, last minus first scan, over follow-up) "
                 "has a patient-bootstrap 95% CI lower bound above 0 (B = 2000, seed 42)",
    "pass": "both tests; with fewer than min_controls controls the size test is not run and the direction test decides",
    "min_controls": 30,
    "r_rule": "95th percentile of the size ratio on simulated no-progression PD cohorts paired with simulated controls, "
              "same unclipped scale (calibrate.py, set A), so such a cohort passes the size test at most 5% of the time",
}
CALIBRATED_CODE = ("transfer.py", "pipeline.py", "calibrate.py")
SKIPPED = {
    "euclidean_kernel_null": "skipped: no region centroids in config",
    "spin_test": "skipped: no region surface coordinates in config",
}


def rhs(lt, k, a, c):
    def f(t, x):
        g = -k * (x @ lt.T) + a * x * (1.0 - x)
        return g if c is None else c * g
    return f


def chunks(patients, size=pl.SOLVER_CHUNK_SIZE):
    buckets, order = {}, []
    for pos, p in enumerate(patients):
        key = tuple(np.round(p["times"] - p["times"][0], 8))
        if key not in buckets:
            buckets[key] = []
            order.append(key)
        buckets[key].append((pos, p))
    packs, left = [], []
    for key in order:
        if len(buckets[key]) >= size:
            packs.append(buckets[key])
        else:
            left.append((key, buckets[key]))
    left.sort(key=lambda kv: kv[0])
    cur = []
    for _, members in left:
        for m in members:
            cur.append(m)
            if len(cur) == size:
                packs.append(cur)
                cur = []
    if cur:
        packs.append(cur)
    out = []
    for members in packs:
        shifted = [np.round(p["times"] - p["times"][0], 8) for _, p in members]
        tu = np.unique(np.concatenate(shifted))
        out.append({
            "times": torch.tensor(tu, dtype=torch.float64),
            "x0": torch.tensor(np.stack([p["values"][0] for _, p in members], axis=0), dtype=torch.float64),
            "values": torch.tensor(np.concatenate([p["values"] for _, p in members], axis=0), dtype=torch.float64),
            "row_ids": torch.tensor(np.concatenate([np.full(len(t), b, dtype=np.int64) for b, t in enumerate(shifted)])),
            "col_ids": torch.tensor(np.concatenate([np.searchsorted(tu, t) for t in shifted]).astype(np.int64)),
            "scan": torch.tensor(np.concatenate([np.arange(len(t)) for t in shifted]).astype(np.int64)),
            "pos": torch.tensor([pos for pos, _ in members], dtype=torch.long),
        })
    return out


def fit_rates(patients, lnp, idx, k=0.5, a=0.7, c=None, free=("k", "a"), lr=1e-2, n_epochs=EPOCHS):
    assert not ("c" in free and ("k" in free or "a" in free)), "c*k and c*a are not separately identifiable: freeze k and a when c is free"
    lt = torch.tensor(lnp, dtype=torch.float64)
    kt = torch.tensor(k, dtype=torch.float64, requires_grad="k" in free)
    at = torch.tensor(a, dtype=torch.float64, requires_grad="a" in free)
    use_c = "c" in free or c is not None
    lc = torch.tensor(float(np.log(1.0 if c is None else c)), dtype=torch.float64, requires_grad="c" in free)
    opt = torch.optim.Adam([p for name, p in (("k", kt), ("a", at), ("c", lc)) if name in free], lr=lr)
    groups = pl.chunks_to_tensors(pl.group_by_shifted_chunks([patients[i] for i in idx]))
    loss = torch.tensor(float("nan"))
    for epoch in range(n_epochs):
        opt.zero_grad()
        f = rhs(lt, kt, at, torch.exp(lc) if use_c else None)
        total = torch.tensor(0.0, dtype=torch.float64)
        n = 0
        for g in groups:
            pred = odeint(f, g["x0"], g["times"], method="dopri5")
            total = total + huber_loss(pred[g["col_ids"], g["row_ids"], :], g["values"], delta=pl.HUBER_DELTA, reduction="sum")
            n += g["values"].numel()
        loss = total / n
        if torch.isnan(loss) or torch.isinf(loss):
            raise RuntimeError(f"NaN/Inf loss at epoch {epoch + 1}")
        loss.backward()
        opt.step()
        with torch.no_grad():
            if "k" in free:
                kt.clamp_(1e-3, 5.0)
            if "a" in free:
                at.clamp_(1e-3, 5.0)
            if "c" in free:
                lc.clamp_(float(np.log(C_MIN)), float(np.log(C_MAX)))
    return {"k": kt.item(), "a": at.item(), "c": float(torch.exp(lc).item()) if use_c else None, "train_huber": loss.item()}


def fit_patient_clock(pts, lnp, k, a, c0, lam, m, lr=1e-2, n_epochs=EPOCHS):
    early = [{"times": p["times"][:m], "values": p["values"][:m]} for p in pts]
    lt = torch.tensor(lnp, dtype=torch.float64)
    kt = torch.tensor(k, dtype=torch.float64)
    at = torch.tensor(a, dtype=torch.float64)
    l0 = float(np.log(c0))
    lc = torch.full((len(pts),), l0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([lc], lr=lr)
    groups = chunks(early)
    for epoch in range(n_epochs):
        opt.zero_grad()
        total = torch.tensor(0.0, dtype=torch.float64)
        n = 0
        for g in groups:
            pred = odeint(rhs(lt, kt, at, torch.exp(lc[g["pos"]])[:, None]), g["x0"], g["times"], method="dopri5")
            total = total + huber_loss(pred[g["col_ids"], g["row_ids"], :], g["values"], delta=pl.HUBER_DELTA, reduction="sum")
            n += g["values"].numel()
        loss = total / n + lam * ((lc - l0) ** 2).mean()
        if torch.isnan(loss) or torch.isinf(loss):
            raise RuntimeError(f"NaN/Inf loss at epoch {epoch + 1}")
        loss.backward()
        opt.step()
        with torch.no_grad():
            lc.clamp_(float(np.log(C_MIN)), float(np.log(C_MAX)))
    return torch.exp(lc).detach().numpy()


def evaluate(pts, lnp, k, a, c=None, skip=1):
    lt = torch.tensor(lnp, dtype=torch.float64)
    kt = torch.tensor(k, dtype=torch.float64)
    at = torch.tensor(a, dtype=torch.float64)
    cs = None if c is None else np.broadcast_to(np.asarray(c, dtype=np.float64), (len(pts),))
    rows = {key: [] for key in ("pos", "gap") + STATS}
    with torch.no_grad():
        for g in chunks(pts):
            cc = None if cs is None else torch.tensor(cs[g["pos"].numpy()], dtype=torch.float64)[:, None]
            pred = odeint(rhs(lt, kt, at, cc), g["x0"], g["times"], method="dopri5")
            keep = g["scan"] >= skip
            pa = pred[g["col_ids"], g["row_ids"], :][keep]
            v = g["values"][keep]
            x0 = g["x0"][g["row_ids"]][keep]
            dp, do = pa - x0, v - x0
            rows["pos"].append(g["pos"][g["row_ids"][keep]].numpy())
            rows["gap"].append(g["times"][g["col_ids"][keep]].numpy())
            rows["hm"].append(huber_loss(pa, v, delta=pl.HUBER_DELTA, reduction="none").sum(1).numpy())
            rows["hp"].append(huber_loss(x0, v, delta=pl.HUBER_DELTA, reduction="none").sum(1).numpy())
            rows["n"].append(np.full(int(keep.sum()), v.shape[1], dtype=np.float64))
            rows["nr"].append(np.ones(int(keep.sum())))
            rows["sp"].append(dp.sum(1).numpy())
            rows["so"].append(do.sum(1).numpy())
            rows["spp"].append((dp * dp).sum(1).numpy())
            rows["soo"].append((do * do).sum(1).numpy())
            rows["spo"].append((dp * do).sum(1).numpy())
    return {key: np.concatenate(val) if val else np.zeros(0) for key, val in rows.items()}


def restart(pts, m):
    return [{"times": p["times"][m - 1:], "values": p["values"][m - 1:]} for p in pts]


def per_patient(rows, n_pat, mask=None):
    m = np.ones(len(rows["pos"]), dtype=bool) if mask is None else mask
    return {key: np.bincount(rows["pos"][m].astype(np.int64), weights=rows[key][m], minlength=n_pat) for key in STATS}


def boot_idx(n):
    return np.random.RandomState(BOOT_SEED).randint(0, n, size=(BOOT_B, n))


def imp_r(s):
    with np.errstate(invalid="ignore", divide="ignore"):
        imp = (s["hp"] - s["hm"]) / s["hp"]
        vp = s["spp"] - s["sp"] ** 2 / s["n"]
        vo = s["soo"] - s["so"] ** 2 / s["n"]
        cov = s["spo"] - s["sp"] * s["so"] / s["n"]
        r = np.where((vp > 1e-15) & (vo > 1e-15), cov / np.sqrt(np.abs(vp * vo)), np.nan)
    return imp, r


def classify(imp, lo, margin=None):
    margin = pl.PD_MARGIN_FRAC if margin is None else margin
    if lo > 0 and imp >= margin:
        return "transfer"
    if lo > 0 and imp > 0:
        return "partial"
    return "none"


def summarize(pp):
    has = pp["nr"] > 0
    n_pat = int(has.sum())
    if n_pat < MIN_CELL:
        return {"suppressed": True, "n_patients": f"<{MIN_CELL}"}
    pp = {key: val[has] for key, val in pp.items()}
    tot = {key: float(val.sum()) for key, val in pp.items()}
    imp, r = imp_r(tot)
    bi = boot_idx(n_pat)
    bimp, br = imp_r({key: val[bi].sum(1) for key, val in pp.items()})
    q = [(1 - CI_LEVEL) / 2 * 100, (1 + CI_LEVEL) / 2 * 100]
    r = float(r)
    return {
        "n_patients": n_pat,
        "n_points": int(tot["nr"]),
        "huber_model": tot["hm"] / tot["n"],
        "huber_persistence": tot["hp"] / tot["n"],
        "improvement": float(imp),
        "improvement_ci": [float(v) for v in np.percentile(bimp, q)],
        "r_change": None if np.isnan(r) else r,
        "r_change_ci": None if np.isnan(r) else [float(v) for v in np.nanpercentile(br, q)],
    }


def shared_stats(pp_clock, pp_refit, e_floor=0.0):
    """Shared-rule statistics for clock_only vs pd_refit on the same test patients and points.

    G = (H_clock_only - H_pd_refit) / H_persistence, which equals I_refit - I_clock: the share of
    persistence error that a PD-specific k,a refit recovers beyond the frozen AD shape.
    E = I_clock / I_refit: the share of the refit's gain over persistence that the frozen shape keeps.
    Both use boot_idx, the same patient resamples as every arm in summarize, so the pairing is exact.
    E is not computed when I_refit or its CI lower bound is at or below e_floor (its denominator
    would sit near zero); G is then reported alone.
    """
    has = pp_clock["nr"] > 0
    if not np.array_equal(has, pp_refit["nr"] > 0) or not np.allclose(pp_clock["hp"], pp_refit["hp"], rtol=1e-12, atol=0.0):
        raise ValueError("shared_stats needs both arms scored on the same patients and points")
    n_pat = int(has.sum())
    if n_pat < MIN_CELL:
        return {"suppressed": True, "n_patients": f"<{MIN_CELL}"}
    hc, hr, hp = pp_clock["hm"][has], pp_refit["hm"][has], pp_clock["hp"][has]
    q = [(1 - CI_LEVEL) / 2 * 100, (1 + CI_LEVEL) / 2 * 100]
    ic, ir = (hp.sum() - hc.sum()) / hp.sum(), (hp.sum() - hr.sum()) / hp.sum()
    bi = boot_idx(n_pat)
    bp = hp[bi].sum(1)
    bic, bir = (bp - hc[bi].sum(1)) / bp, (bp - hr[bi].sum(1)) / bp
    ir_lo = float(np.percentile(bir, q[0]))
    out = {
        "n_patients": n_pat,
        "I_clock": float(ic), "I_clock_ci": [float(v) for v in np.percentile(bic, q)],
        "I_refit": float(ir), "I_refit_ci": [ir_lo, float(np.percentile(bir, q[1]))],
        "G": float(ir - ic), "G_ci": [float(v) for v in np.percentile(bir - bic, q)],
        "E_floor": e_floor,
    }
    if ir > e_floor and ir_lo > e_floor:
        out.update(E=float(ic / ir), E_ci=[float(v) for v in np.percentile(bic / bir, q)], E_computed=True, E_reason=None)
    else:
        out.update(E=None, E_ci=None, E_computed=False,
                   E_reason=f"I_refit {ir:.4f} (CI lower {ir_lo:.4f}) at or below the floor {e_floor}; G reported alone")
    return out


def paired_diff(pp_a, pp_b):
    """I_a - I_b on the same test patients and points, from the same patient resamples (boot_idx)."""
    sh = shared_stats(pp_b, pp_a)
    if sh.get("suppressed"):
        return sh
    return {"n_patients": sh["n_patients"], "I_a": sh["I_refit"], "I_b": sh["I_clock"], "diff": sh["G"], "diff_ci": sh["G_ci"]}


def verdict(gate_label, shared, signal_ok=None, stat=None, margin=None):
    """Final label. Order: signal check, then the Nov 4 gate categories, then the shared-rule interval.

    signal_ok None means no signal criterion is registered yet; False makes the result inconclusive
    whatever the gate says. Only a gate label of "transfer" reaches the shared-rule interval. A bound
    exactly at the margin counts as touching it, so the result is then inconclusive (interval).
    """
    if signal_ok is False:
        return "inconclusive (signal)"
    if gate_label == "none":
        return "no transfer"
    if gate_label == "partial":
        return "partial transfer"
    if gate_label != "transfer":
        raise ValueError(f"unknown gate label {gate_label!r}")
    if stat is None or margin is None:
        return NOT_REGISTERED
    if shared.get("suppressed"):
        return "inconclusive (interval)"
    if stat == "G":
        lo, hi = shared["G_ci"]
        shared_side, differs_side = hi < margin, lo > margin
    elif stat == "E":
        if not shared["E_computed"]:
            return "inconclusive (interval)"
        lo, hi = shared["E_ci"]
        shared_side, differs_side = lo > margin, hi < margin
    else:
        raise ValueError(f"unknown shared-rule statistic {stat!r}")
    if shared_side:
        return "shared rule supported"
    if differs_side:
        return "useful but rule differs"
    return "inconclusive (interval)"


def load_calibration(path):
    """The shared-rule settings chosen by calibrate.py: statistic, margin and E floor (None when unset)."""
    if path is None:
        return None
    rep = json.loads(Path(path).read_text())
    chosen = rep.get("chosen") or {}
    return {"path": str(path), "statistic": chosen.get("statistic"), "margin": chosen.get("margin"),
            "e_floor": rep.get("e_floor", 0.0), "report": rep}


def laplacian(W):
    d = W.sum(axis=1)
    di = np.diag(1.0 / np.sqrt(d))
    lap = np.eye(len(W)) - di @ W @ di
    e = np.linalg.eigvalsh(lap)
    assert e.min() >= -1e-10 and e.max() <= 2.0 + 1e-10, "null Laplacian eigenvalues outside [0, 2]"
    return lap


def shuffle_connectome(W, rng):
    n = len(W)
    adj = W > 0
    edges = np.argwhere(np.triu(adj, 1))
    ne = len(edges)
    for _ in range(SWAPS_PER_EDGE * ne):
        e1, e2 = rng.randint(ne, size=2)
        a, b = edges[e1]
        c, d = edges[e2]
        if rng.rand() < 0.5:
            c, d = d, c
        if len({a, b, c, d}) < 4 or adj[a, d] or adj[c, b]:
            continue
        adj[a, b] = adj[b, a] = adj[c, d] = adj[d, c] = False
        adj[a, d] = adj[d, a] = adj[c, b] = adj[b, c] = True
        edges[e1] = (a, d)
        edges[e2] = (c, b)
    s = W.sum(axis=1)
    wv = np.sort(W[np.triu_indices(n, 1)])
    wv = wv[wv > 0]
    assert len(wv) == ne
    left = np.ones(ne, dtype=bool)
    srem = s.copy()
    out = np.zeros_like(W)
    while left.any():
        live = np.flatnonzero(left)
        o = np.maximum(srem[edges[live, 0]], 0) * np.maximum(srem[edges[live, 1]], 0)
        pick = rng.randint(len(live))
        rank = int((o < o[pick]).sum())
        i, j = edges[live[pick]]
        out[i, j] = out[j, i] = wv[rank]
        srem[i] -= wv[rank]
        srem[j] -= wv[rank]
        wv = np.delete(wv, rank)
        left[live[pick]] = False
    assert np.allclose(out, out.T) and (out.sum(axis=1) > 0).all()
    assert ((out > 0).sum(axis=1) == (W > 0).sum(axis=1)).all(), "degree not preserved"
    return out, float(np.corrcoef(s, out.sum(axis=1))[0, 1])


def null_trial(ad, pdp, lnp, ad_tr, pd_tr, test, n_epochs=EPOCHS):
    adf = fit_rates(ad, lnp, ad_tr, n_epochs=n_epochs)
    clk = fit_rates(pdp, lnp, pd_tr, k=adf["k"], a=adf["a"], c=1.0, free=("c",), n_epochs=n_epochs)
    tot = {key: float(val.sum()) for key, val in per_patient(evaluate(test, lnp, adf["k"], adf["a"], clk["c"]), len(test)).items()}
    imp, r = imp_r(tot)
    return {"k": adf["k"], "a": adf["a"], "c": clk["c"], "improvement": float(imp), "r_change": float(r)}


def ratio_ci(pts, lnp, idx, fit, n_refit, n_epochs=REFIT_EPOCHS):
    rng = np.random.RandomState(BOOT_SEED)
    vals = []
    for b in range(n_refit):
        s = idx[rng.randint(0, len(idx), size=len(idx))]
        r = fit_rates(pts, lnp, s, k=fit["k"], a=fit["a"], n_epochs=n_epochs)
        vals.append(r["a"] / r["k"])
    q = [(1 - CI_LEVEL) / 2 * 100, (1 + CI_LEVEL) / 2 * 100]
    return {"a_over_k": fit["a"] / fit["k"], "ci": [float(v) for v in np.percentile(vals, q)] if vals else None, "n_refit": n_refit, "refit_epochs": n_epochs}


def signal_check(pts, idx, split_name):
    d, dy = [], []
    for i in idx:
        dv = np.abs(np.diff(pts[i]["values"], axis=0))
        d.append(dv.ravel())
        dy.append((dv / np.diff(pts[i]["times"])[:, None]).ravel())
    out = {"split": split_name, "n_patients": len(idx), "noise_sigma": NOISE_SIGMA, "pure_noise_mean_abs_dx": 2 * NOISE_SIGMA / np.sqrt(np.pi)}
    if len(idx) < MIN_CELL:
        out["suppressed"] = True
        return out
    out["mean_abs_dx"] = float(np.concatenate(d).mean())
    out["mean_abs_dx_per_year"] = float(np.concatenate(dy).mean())
    return out


TRAIN_CHECK_FRACTIONS = (0.40, 0.20)


def mean_abs_change_per_year(pts, idx, key="values", max_gap=None):
    """Mean over consecutive-scan pairs and regions of |change| / gap, and how many patients had a pair."""
    vals, n_pat = [], 0
    for i in idx:
        p = pts[i]
        g = np.diff(p["times"])
        keep = g <= max_gap + 1e-9 if max_gap is not None else np.ones(len(g), dtype=bool)
        if keep.any():
            n_pat += 1
            vals.append((np.abs(np.diff(p[key], axis=0))[keep] / g[keep][:, None]).ravel())
    return (float(np.concatenate(vals).mean()) if vals else None), n_pat


def signal_test(pts, idx, controls, r=None, min_controls=SIGNAL_RULE["min_controls"]):
    """The registered signal criterion on PD train only (SIGNAL_RULE). Size: unclipped change per year
    against healthy controls; direction: burden slope CI above 0. ok is None when r is not registered."""
    out = {"n_patients": len(idx), "r": r, "min_controls": min_controls}
    if len(idx) < MIN_CELL:
        return dict(out, suppressed=True, ok=None)
    med = float(np.median(np.concatenate([np.diff(pts[i]["times"]) for i in idx])))
    has_u = all("u" in pts[i] for i in idx) and all("u" in c for c in controls)
    key = "u" if has_u else "values"
    s, _ = mean_abs_change_per_year(pts, idx, key)
    f, n_hc = mean_abs_change_per_year(controls, range(len(controls)), key, max_gap=med) if controls else (None, 0)
    size_run = n_hc >= min_controls and f is not None and f > 0
    ratio = s / f if size_run else None
    slope = np.array([(pts[i]["values"][-1].sum() - pts[i]["values"][0].sum()) / (pts[i]["times"][-1] - pts[i]["times"][0]) for i in idx])
    boot = slope[boot_idx(len(slope))].mean(axis=1)
    lo, hi = (float(v) for v in np.percentile(boot, [(1 - CI_LEVEL) / 2 * 100, (1 + CI_LEVEL) / 2 * 100]))
    direction_ok = lo > 0
    size_ok = (ratio >= r) if (size_run and r is not None) else None
    ok = None if r is None else (direction_ok and (size_ok if size_run else True))
    return dict(out, scale=key, median_gap=med, pd_change_per_year=s, control_change_per_year=f, n_controls=n_hc,
                size_run=size_run, size_ratio=ratio, size_ok=size_ok, slope_mean=float(slope.mean()), slope_ci=[lo, hi],
                direction_ok=direction_ok, ok=ok)


def coarse(vals, step, cap=None):
    """Distribution of vals rounded to `step` (capped at `cap`), as calibration values/probs. A bin with
    fewer than MIN_CELL entries is merged into its nearest bin, so no small count is printed."""
    v = np.round(np.asarray(vals, dtype=float) / step) * step
    if cap is not None:
        v = np.minimum(v, cap)
    keys, counts = np.unique(v, return_counts=True)
    bins = {float(k): int(c) for k, c in zip(keys, counts)}
    while len(bins) > 1 and min(bins.values()) < MIN_CELL:
        b = min(bins, key=lambda x: (bins[x], x))
        near = min((x for x in bins if x != b), key=lambda x: (abs(x - b), -bins[x]))
        bins[near] += bins.pop(b)
    tot = sum(bins.values())
    keys = sorted(bins)
    return {"values": [round(k, 4) for k in keys], "probs": [round(bins[k] / tot, 4) for k in keys]}


def describe(pts, idx):
    """Aggregates over the patients in idx only: scan counts, gaps, zero share, observed change. No fit."""
    if len(idx) < MIN_CELL:
        return {"n_patients": len(idx), "suppressed": True}
    sel = [pts[i] for i in idx]
    gaps = np.concatenate([np.diff(p["times"]) for p in sel])
    allv = np.concatenate([p["values"] for p in sel])
    both0, dxy, sgn = [], [], []
    for p in sel:
        v, g = p["values"], np.diff(p["times"])
        both0.append(((v[:-1] == 0) & (v[1:] == 0)).mean(axis=1))
        dxy.append(np.abs(np.diff(v, axis=0)).mean(axis=1) / g)
        sgn.append((v[1:].sum(axis=1) - v[:-1].sum(axis=1)) / g)
    dxy, sgn = np.concatenate(dxy), np.concatenate(sgn)
    q = lambda x: [round(float(t), 4) for t in np.percentile(x, [10, 25, 50, 75, 90])]
    return {"n_patients": len(idx), "n_intervals": int(len(gaps)),
            "scans": coarse([len(p["times"]) for p in sel], 1, cap=6), "gap_years": coarse(gaps, 0.5),
            "gap_quantiles_10_25_50_75_90": q(gaps), "follow_up_years_quantiles": q([p["times"][-1] - p["times"][0] for p in sel]),
            "zero_share": float((allv == 0).mean()), "one_share": float((allv == 1).mean()),
            "zero_both_scans_share": float(np.concatenate(both0).mean()),
            "mean_abs_dx_per_year": float(dxy.mean()), "mean_abs_dx_per_year_quantiles": q(dxy),
            "mean_burden_change_per_year": float(sgn.mean()), "baseline_mean_x": float(np.mean([p["values"][0].mean() for p in sel]))}


def hc_noise(path, region_order, max_gap=None):
    """Measurement noise in w units from healthy controls with 2+ scans: consecutive differences of raw
    w-scores (aging is regressed out, so their expected change is 0). sigma_w = 1.4826 * MAD(dw) / sqrt(2),
    with the plain SD version beside it; x = clip(-w, 0, 3) / 3, so sigma_x = sigma_w / 3. The controls
    also define the w reference, so this is in-sample and may slightly understate the noise."""
    df = pd.read_csv(path)
    d, n_hc = [], 0
    for _, g in df.groupby("patient_id"):
        g = g.sort_values("time_years")
        if len(g) < 2:
            continue
        w, t = g[region_order].to_numpy(dtype=float), g["time_years"].to_numpy(dtype=float)
        keep = np.diff(t) <= max_gap if max_gap is not None else np.ones(len(t) - 1, dtype=bool)
        if keep.any():
            n_hc += 1
            d.append(np.diff(w, axis=0)[keep].ravel())
    d = np.concatenate(d) if d else np.array([])
    if n_hc < MIN_CELL or d.size == 0:
        return {"n_controls": n_hc, "suppressed": True}
    mad = float(np.median(np.abs(d - np.median(d))))
    s_mad, s_sd = 1.4826 * mad / np.sqrt(2), float(np.std(d)) / np.sqrt(2)
    return {"n_controls": n_hc, "n_region_differences": int(d.size), "max_gap_years": max_gap,
            "sigma_w_mad": float(s_mad), "sigma_w_sd": float(s_sd), "sigma_x_mad": float(s_mad / 3), "mean_dw": float(d.mean())}


def train_checks(args, hc_path=None):
    """Train-only descriptors for the final calibration (no model fit, no performance of any kind).
    PD uses the first 40% of the registered permutation, which is training data under both candidate
    splits (40/20/40 and 70/15/15); AD uses its registered train split. Nothing is printed per patient."""
    gt, W, L, ad, pdp = load_cohorts(args.ad_source, args.pd_source, getattr(args, "pd_max_years", None))
    n = len(pdp)
    tr40 = pl.patient_split(n, fractions=TRAIN_CHECK_FRACTIONS)[0]
    for fr in ((0.70, 0.15), tuple(SPLIT_FRACTIONS["pd"])):
        assert set(tr40) <= set(pl.patient_split(n, fractions=fr)[0]), "the 40% set is not inside a candidate train split"
    ad_tr = pl.patient_split(len(ad), fractions=SPLIT_FRACTIONS["ad"])[0]
    out = {"pd_n_patients": n, "ad_n_patients": len(ad), "pd_train40": describe(pdp, tr40), "ad_train": describe(ad, ad_tr)}
    if hc_path is None and args.pd_source in PD_FILES:
        hc_path = pl.REAL_DIR / HC_PPMI_NAME
    out["hc_noise"] = None
    if hc_path is not None and Path(hc_path).exists():
        med = (out["pd_train40"].get("gap_quantiles_10_25_50_75_90") or [None] * 5)[2]
        hc_pts = load_ppmi(Path(hc_path), gt["region_order"], "PPMI healthy controls")
        out["hc_all"] = describe(hc_pts, range(len(hc_pts)))
        out["hc_noise"] = {"all_gaps": hc_noise(hc_path, gt["region_order"]),
                           "gaps_up_to_pd_median": hc_noise(hc_path, gt["region_order"], max_gap=med) if med else None}
    print("\n[TRAIN CHECKS] descriptors only: PD = first 40% of the permutation (train under 40/20/40 and 70/15/15), "
          "AD = its train split. No model fit, no PD test patient, no per-patient value.")
    print(f"  PD patients {n} (train40 {len(tr40)}), AD patients {len(ad)} (train {len(ad_tr)})")
    for name in ("pd_train40", "ad_train", "hc_all"):
        d = out.get(name)
        if d is None:
            continue
        if d.get("suppressed"):
            print(f"  {name}: fewer than {MIN_CELL} patients, suppressed")
            continue
        print(f"  {name}: scans {d['scans']}; gaps (0.5 y bins) {d['gap_years']}; gap quantiles {d['gap_quantiles_10_25_50_75_90']}")
        print(f"    zero share {100 * d['zero_share']:.1f}% (both scans of a pair {100 * d['zero_both_scans_share']:.1f}%), "
              f"at 1: {100 * d['one_share']:.2f}%; mean |dx|/yr {d['mean_abs_dx_per_year']:.4f} {d['mean_abs_dx_per_year_quantiles']}; "
              f"mean burden change/yr {d['mean_burden_change_per_year']:+.4f}; baseline mean x {d['baseline_mean_x']:.4f}")
    hc = out["hc_noise"]
    if hc is None:
        print("  healthy-control noise: no control file" + ("" if args.pd_source in PD_FILES else " (synthetic run)"))
    else:
        for k, h in hc.items():
            if h is None or h.get("suppressed"):
                print(f"  healthy-control noise ({k}): fewer than {MIN_CELL} controls or no pairs, suppressed")
            else:
                print(f"  healthy-control noise ({k}): {h['n_controls']} controls; sigma_w {h['sigma_w_mad']:.4f} (MAD), "
                      f"{h['sigma_w_sd']:.4f} (SD); sigma_x {h['sigma_x_mad']:.4f}; mean dw {h['mean_dw']:+.4f}")
    print("\n[TRAIN CHECKS JSON]")
    print(json.dumps(out, sort_keys=True))
    return 0


def git_info():
    here = Path(__file__).resolve().parent
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True).stdout.strip())
    except OSError:
        head, dirty = "", None
    return head or "unknown", dirty


def manifest_record(source):
    name = MANIFEST_FILES.get(source)
    if name is None:
        return None
    path = pl.REAL_DIR / (name + ".manifest.json")
    if not path.exists():
        return {"missing": True}
    m = json.loads(path.read_text())
    return {"options": m["options"], "output_sha256": m["output_sha256"], "inputs": m["inputs"]}


def file_sha256(path):
    """Raw-byte SHA-256, the same as the prep manifests' output_sha256."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def input_files(ad_source, pd_source):
    """Every file a transfer run reads, by role."""
    if ad_source == "synthetic":
        d = pl.SYNTH_DIR
        files = {"connectome": d / "synthetic_connectome.csv", "ad": d / "Ad_atrophy_longitudinal.csv", "pd": d / "Pd_atrophy_longitudinal.csv"}
    else:
        files = {"connectome": pl.REAL_DIR / "connectome_82region.csv",
                 "ad": pl.REAL_DIR / (MANIFEST_FILES.get(ad_source) or "Ad_atrophy_real.csv"), "pd": pl.REAL_DIR / PD_FILES[pd_source]}
    files["ground_truth"] = pl.CONFIG_DIR / "ground_truth_params.json"
    return files


def input_sha256(ad_source, pd_source):
    return {role: file_sha256(path) if path.exists() else None for role, path in input_files(ad_source, pd_source).items()}


def registered_constants():
    """Settings that change results but live in code; the code hashes cover them too, this makes them readable."""
    import inspect
    return {"huber_delta": pl.HUBER_DELTA, "z_cap": pl.Z_CAP, "null_seed": NULL_SEED, "swaps_per_edge": SWAPS_PER_EDGE,
            "noise_sigma": NOISE_SIGMA, "fit_lr": inspect.signature(fit_rates).parameters["lr"].default,
            "patient_clock_lr": inspect.signature(fit_patient_clock).parameters["lr"].default,
            "k_a_clamp": [1e-3, 5.0], "optimizer": "Adam", "solver": "dopri5, torchdiffeq default tolerances", "dtype": "float64",
            "train_check_fractions": list(TRAIN_CHECK_FRACTIONS)}


def library_versions():
    import scipy
    import torchdiffeq
    return {"python": sys.version.split()[0], "torch": torch.__version__, "torchdiffeq": getattr(torchdiffeq, "__version__", None),
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__}


def git_rule_problems(path, files=CALIBRATED_CODE, cwd=None):
    """Real-data evaluation needs the rule file committed unchanged, its commit on a remote-tracking
    branch (pushed and fetched), and no uncommitted change to the analysis code."""
    here = Path(cwd) if cwd else Path(__file__).resolve().parent
    git = lambda *a: subprocess.run(["git", *a], cwd=here, capture_output=True, text=True)
    top = git("rev-parse", "--show-toplevel")
    if top.returncode:
        return ["not inside a git repository"]
    try:
        rel = Path(path).resolve().relative_to(Path(top.stdout.strip()).resolve()).as_posix()
    except ValueError:
        return [f"the rule file {Path(path).name} is outside the repository; use --prereg-path prereg/prereg.json"]
    probs = []
    if git("ls-files", "--error-unmatch", rel).returncode:
        probs.append("the rule file is not committed")
    elif git("diff", "--quiet", "HEAD", "--", rel).returncode:
        probs.append("the rule file differs from its committed version")
    else:
        last = git("log", "-n1", "--format=%H", "--", rel).stdout.strip()
        if not git("branch", "-r", "--contains", last).stdout.strip():
            probs.append("the commit with the rule file is on no remote-tracking branch: push it (then fetch) first")
    dirty = [f for f in files if git("diff", "--quiet", "HEAD", "--", f).returncode]
    if dirty:
        probs.append(f"uncommitted changes to {', '.join(dirty)}")
    return probs


def file_sha256_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def code_sha256():
    """LF-normalised SHA-256 of the files whose behaviour the calibration depends on."""
    here = Path(__file__).resolve().parent
    return {name: file_sha256_lf(here / name) for name in CALIBRATED_CODE}


def signal_spec(args):
    """The registered signal criterion: SIGNAL_RULE with the ratio r from the calibration report."""
    cal = load_calibration(getattr(args, "calibration", None))
    sig = (cal["report"].get("signal") or {}) if cal else {}
    if sig.get("r") is None:
        return None
    return dict(SIGNAL_RULE, r=sig["r"], calibration_report_sha256=file_sha256_lf(cal["path"]))


def shared_rule_spec(args):
    """The registered shared-rule settings, taken from the calibration report given by --calibration."""
    cal = load_calibration(getattr(args, "calibration", None))
    if cal is None:
        return None
    rep = cal["report"]
    return {"statistic": cal["statistic"], "margin": cal["margin"], "e_floor": cal["e_floor"], "e_floor_rule": rep.get("e_floor_rule"),
            "calibration_report_sha256": file_sha256_lf(cal["path"]), "calibration_params_sha256": rep.get("params_sha256"),
            "calibration_code_sha256": rep.get("code_sha256"), "calibration_status": rep.get("status"),
            "claim": rep.get("claim"), "plain_result": rep.get("plain_result")}


def registration_problems(spec):
    """Every reason this spec cannot be registered or evaluated; an empty list means it can.

    Real-data registration also needs a final, non-stale calibration report that chose a statistic
    and margin, and a registered signal criterion. Synthetic runs need neither, so the synthetic
    tests and controls can run with a provisional report or none.
    """
    probs = []
    if pl.PD_MARGIN_FRAC is None:
        probs.append("PD_MARGIN_FRAC is None")
    for who, rec in (spec.get("prep_manifests") or {}).items():
        if rec is not None and rec.get("missing"):
            probs.append(f"no prep manifest for the {who} cohort. Re-run its prep script so it writes one")
        elif rec is not None and rec["options"].get("icv"):
            probs.append(f"the {who} cohort was built with --icv, which is not part of the registered design")
    if spec.get("ad_source") != "synthetic" or spec.get("pd_source") != "synthetic":
        sr = spec.get("shared_rule")
        if sr is None:
            probs.append("no calibration report given (--calibration)")
        else:
            if sr["statistic"] is None or sr["margin"] is None:
                probs.append("the calibration report chose no statistic and margin: " + str(sr.get("plain_result")))
            if sr["calibration_status"] != "final":
                probs.append(f"the calibration report is '{sr['calibration_status']}', not 'final'")
            if sr["calibration_code_sha256"] != code_sha256():
                probs.append("the calibration is stale: transfer.py, pipeline.py or calibrate.py changed after it ran")
        if spec.get("signal_criterion") is None:
            probs.append("no signal criterion registered yet")
        for role, sha in (spec.get("data_sha256") or {}).items():
            if sha is None:
                probs.append(f"input file missing: {role}")
        for who, rec in (spec.get("prep_manifests") or {}).items():
            sha = (spec.get("data_sha256") or {}).get(who)
            if rec is not None and not rec.get("missing") and sha is not None and rec["output_sha256"] != sha:
                probs.append(f"the {who} file changed after its prep manifest was written")
    return probs


def mismatched_keys(spec, old):
    want = json.loads(json.dumps(spec))
    return [key for key in want if old.get(key) != want[key]]


def prereg_spec(args):
    spec = {
        "margin_frac": pl.PD_MARGIN_FRAC,
        "gate_rule": RULE,
        "gate_thresholds": {"transfer_min_improvement": pl.PD_MARGIN_FRAC, "ci_lower_must_exceed": 0.0},
        "verdicts": VERDICTS,
        "verdict_order": "signal check, then the gate categories, then (gate transfer only) the shared-rule interval",
        "shared_rule": shared_rule_spec(args),
        "signal_criterion": signal_spec(args),
        "ad_indomain_reference": {"value": pl.AD_INDOMAIN_REF, "note": "reference only, not a threshold"},
        "primary_metric": "t>0 Huber improvement over persistence, paired patient bootstrap, percentile CI",
        "primary_condition": PRIMARY,
        "comparisons": COMPARISONS,
        "seed": pl.SEED,
        "split_fractions": {key: list(val) for key, val in SPLIT_FRACTIONS.items()},
        "bootstrap_b": BOOT_B,
        "bootstrap_seed": BOOT_SEED,
        "ci_level": CI_LEVEL,
        "ad_source": args.ad_source,
        "pd_source": args.pd_source,
        "n_null": args.n_null,
        "n_refit": args.n_refit,
        "refit_epochs": REFIT_EPOCHS,
        "fit_epochs": EPOCHS,
        "c_bounds": [C_MIN, C_MAX],
        "lam_grid": LAM_GRID,
        "forecast_scans": FORECAST_SCANS,
        "patient_clock_baseline": "forecast restarted from the last observed scan, compared with that scan carried forward",
        "min_cell": MIN_CELL,
        "constants": registered_constants(),
        "library_versions": library_versions(),
        "code_sha256": code_sha256(),
        "data_sha256": input_sha256(args.ad_source, args.pd_source),
    }
    spec["pd_max_years"] = getattr(args, "pd_max_years", None)
    spec["prep_manifests"] = None if args.ad_source == "synthetic" else {"ad": manifest_record(args.ad_source), "pd": manifest_record(args.pd_source)}
    return spec


def write_prereg(spec, path):
    probs = registration_problems(spec)
    if probs:
        for p in probs:
            print(f"[PREREG] STOP: {p}")
        return 1
    if path.exists():
        old = json.loads(path.read_text())
        if {key: old.get(key) for key in spec} == json.loads(json.dumps(spec)):
            print(f"[PREREG] {path} already registered with identical content, left unchanged")
            return 0
        print(f"[PREREG] STOP: {path} exists with different content. It is never overwritten; move it aside deliberately first.")
        return 1
    head, dirty = git_info()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(spec, git_head=head, git_dirty=dirty, written_utc=datetime.now(timezone.utc).isoformat()), indent=1))
    print(f"[PREREG] written: {path} (git {head[:10]}{' dirty' if dirty else ''})")
    return 0


def gate(spec, path):
    if pl.PD_MARGIN_FRAC is None:
        print("[PREREG GATE] STOP: PD_MARGIN_FRAC is None, test evaluation refused")
        return False
    if not path.exists():
        print(f"[PREREG GATE] STOP: {path} missing. Run with --write-prereg first; test evaluation refused")
        return False
    old = json.loads(path.read_text())
    bad = mismatched_keys(spec, old)
    if bad:
        print(f"[PREREG GATE] STOP: prereg.json does not match the code/flags on: {', '.join(bad)}. Test evaluation refused")
        return False
    probs = registration_problems(spec)
    if spec.get("ad_source") != "synthetic" or spec.get("pd_source") != "synthetic":
        probs += git_rule_problems(path)
    if probs:
        print(f"[PREREG GATE] STOP: {'; '.join(probs)}. Test evaluation refused")
        return False
    head, _ = git_info()
    print(f"[PREREG GATE] OK: matches {path.name} (registered at git {str(old.get('git_head'))[:10]}, now {head[:10]})")
    return True


def load_ppmi(path, region_order, label="PPMI PD"):
    """PPMI patients on the model scale x = clip(-w, 0, 3) / 3, each also carrying the unclipped
    u = -w / 3 used only by the signal size test."""
    assert path.exists(), f"{path.name} not found -- run prep_ppmi.py first"
    _, raw = pl.load_atrophy(path, "PD", region_order)
    pts, _ = pl.atrophy_score_normalize_patients(raw, label)
    assert [p["patient_id"] for p in pts] == [q["patient_id"] for q in raw], "patient order changed in the transform"
    for p, q in zip(pts, raw):
        p["u"] = -np.asarray(q["values"], dtype=float) / pl.Z_CAP
    return pts


def load_cohorts(ad_source, pd_source, pd_max_years=None):
    if ad_source == "synthetic":
        assert pd_source == "synthetic", "synthetic AD pairs only with synthetic PD"
        gt, W, L, ad, pdp, _, _ = pl.load_and_validate("synthetic")
        pdp = pl.filter_pd_window(pdp, pd_max_years)
        return gt, W, L, ad, pdp
    assert pd_source in PD_FILES, "real AD pairs only with a PPMI cohort (ppmi, or ppmi-hc for the negative control)"
    gt, W, L, ad_raw, _, _, _ = pl.load_and_validate(ad_source)
    ad, _ = pl.atrophy_score_normalize_patients(ad_raw, f"{ad_source} AD")
    pdp = load_ppmi(pl.REAL_DIR / PD_FILES[pd_source], gt["region_order"], PD_LABELS[pd_source])
    pdp = pl.filter_pd_window(pdp, pd_max_years)
    return gt, W, L, ad, pdp


def show(name, s, label=None):
    if s.get("suppressed"):
        print(f"  {name:<30} suppressed (<{MIN_CELL} patients)")
        return
    lo, hi = s["improvement_ci"]
    r = "n/a" if s["r_change"] is None else f"{s['r_change']:.3f} [{s['r_change_ci'][0]:.3f}, {s['r_change_ci'][1]:.3f}]"
    print(f"  {name:<30} {s['n_patients']:>5} {s['n_points']:>6} {s['huber_model']:>10.6f} {100 * s['improvement']:>+8.2f}% "
          f"[{100 * lo:+.2f}, {100 * hi:+.2f}]  r={r}{'  -> ' + label if label else ''}")


def shared_lines(s):
    if s.get("suppressed"):
        return [f"suppressed (<{MIN_CELL} patients)"]
    g0, g1 = s["G_ci"]
    out = [f"I_clock {100 * s['I_clock']:+.2f}%, I_refit {100 * s['I_refit']:+.2f}% "
           f"[{100 * s['I_refit_ci'][0]:+.2f}, {100 * s['I_refit_ci'][1]:+.2f}] ({s['n_patients']} patients)",
           f"G = I_refit - I_clock = {s['G']:+.4f} [{g0:+.4f}, {g1:+.4f}]"]
    if s["E_computed"]:
        out.append(f"E = I_clock / I_refit = {s['E']:.4f} [{s['E_ci'][0]:.4f}, {s['E_ci'][1]:.4f}]")
    else:
        out.append(f"E not computed: {s['E_reason']}")
    return out


def write_summary(summary, results_dir):
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    lines = ["# CrossSpread-ODE transfer summary", "", f"Primary ({PRIMARY}) gate: **{summary['primary_label']}**", "",
             f"Verdict: **{summary['verdict']}**", "",
             "| condition | n patients | n points | Huber | vs persistence | 95% CI | r(change) | 95% CI | label |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, s in summary["conditions"].items():
        if s.get("suppressed"):
            lines.append(f"| {name} | <{MIN_CELL} | suppressed | | | | | | |")
            continue
        r = "n/a" if s["r_change"] is None else f"{s['r_change']:.3f}"
        rci = "" if s["r_change"] is None else f"[{s['r_change_ci'][0]:.3f}, {s['r_change_ci'][1]:.3f}]"
        lines.append(f"| {name} | {s['n_patients']} | {s['n_points']} | {s['huber_model']:.6f} | {100 * s['improvement']:+.2f}% | "
                     f"[{100 * s['improvement_ci'][0]:+.2f}, {100 * s['improvement_ci'][1]:+.2f}] | {r} | {rci} | {summary['labels'].get(name, '')} |")
    nl = summary["nulls"]
    lines += ["", "## Fits", ""] + [f"- {key}: {json.dumps(val)}" for key, val in summary["fits"].items()]
    lines += ["", "## a/k (clock-free shape)", ""] + [f"- {key}: {val['a_over_k']:.4f} CI {val['ci']} (n_refit={val['n_refit']})" for key, val in summary["ratios"].items()]
    lines += ["", "## Shuffled-connectome nulls (each with its own AD k,a refit)", "",
              f"- n_null: {nl['n_null']}, real improvement: {100 * nl['real_improvement']:+.2f}%, empirical p: {nl['p']}",
              f"- null improvement min/median/max: {nl['improvement_range']}", f"- mean strength correlation: {nl['mean_strength_corr']}"]
    sr = summary["shared_rule"]
    lines += ["", "## Shared-rule statistics (clock_only vs pd_refit, PD test, same resamples as every arm)", "",
              f"- criterion: {'statistic ' + str(sr['statistic']) + ', margin ' + str(sr['margin']) if sr['statistic'] is not None else 'not registered'}"]
    lines += [f"- {v}" for v in shared_lines(summary["shared"])]
    nd = summary.get("ndm")
    if nd:
        net = nd["clock_minus_ndm"]
        lines += ["", "## Growth term (clock_only minus ndm_clock, PD test, same resamples)", "",
                  f"- NDM fits: AD k={nd['ad_k']:.4f} (a = 0), PD clock c={nd['pd_c']:.4f}",
                  "- suppressed" if net.get("suppressed") else
                  f"- I_clock {100 * net['I_a']:+.2f}% minus I_ndm_clock {100 * net['I_b']:+.2f}% = {100 * net['diff']:+.2f} points "
                  f"[{100 * net['diff_ci'][0]:+.2f}, {100 * net['diff_ci'][1]:+.2f}]"]
    lines += ["", "## Signal test (PD train only)", "", f"- {json.dumps(summary.get('signal_test'))}"]
    lines += ["", "## PD signal check", "", f"- {json.dumps(summary['signal'])}", "", "## Skipped", ""] + [f"- {key}: {val}" for key, val in SKIPPED.items()]
    (results_dir / "summary.md").write_text("\n".join(lines) + "\n")


def run(args):
    results_dir = Path(args.results_dir) if getattr(args, "results_dir", None) else pl.BASE_DIR / "results"
    spec = prereg_spec(args)
    path = Path(args.prereg_path) if getattr(args, "prereg_path", None) else results_dir / "prereg.json"
    if args.write_prereg:
        return write_prereg(spec, path)
    if not gate(spec, path):
        return 1
    cal = load_calibration(getattr(args, "calibration", None))
    stat, margin = (cal["statistic"], cal["margin"]) if cal else (None, None)
    if cal:
        stale = cal["report"].get("code_sha256") != code_sha256()
        print(f"\n[CALIBRATION] {Path(cal['path']).name}: status {cal['report'].get('status')}, statistic {stat}, margin {margin}, "
              f"E floor {cal['e_floor']}{'; STALE: code changed after this calibration ran' if stale else ''}")
    gt, W, L, ad, pdp = load_cohorts(args.ad_source, args.pd_source, getattr(args, "pd_max_years", None))
    ad_tr, ad_va, ad_te = pl.patient_split(len(ad), fractions=SPLIT_FRACTIONS["ad"])
    pd_tr, pd_va, pd_te = pl.patient_split(len(pdp), fractions=SPLIT_FRACTIONS["pd"])
    print(f"\n[TRANSFER SPLITS] AD train={len(ad_tr)} val={len(ad_va)} test={len(ad_te)} | PD train={len(pd_tr)} val={len(pd_va)} test={len(pd_te)}")
    sig = signal_check(pdp, pd_tr, "PD train")
    print(f"\n[PD SIGNAL CHECK] split={sig['split']} n_patients={sig['n_patients']} (PD test never used)")
    if not sig.get("suppressed"):
        print(f"  mean |dx| between consecutive scans: {sig['mean_abs_dx']:.4f} ({sig['mean_abs_dx_per_year']:.4f}/yr) "
              f"vs noise sigma {NOISE_SIGMA}; pure noise alone gives {sig['pure_noise_mean_abs_dx']:.4f}")
    print("\n[FITS] AD k,a on AD train; PD k,a on PD train; clock c on PD train with AD k,a frozen")
    adf = fit_rates(ad, L, ad_tr)
    pdf = fit_rates(pdp, L, pd_tr)
    clk = fit_rates(pdp, L, pd_tr, k=adf["k"], a=adf["a"], c=1.0, free=("c",))
    print(f"  AD: k={adf['k']:.4f} a={adf['a']:.4f} | PD refit: k={pdf['k']:.4f} a={pdf['a']:.4f} | PD clock c={clk['c']:.4f}")
    ndm = fit_rates(ad, L, ad_tr, a=0.0, free=("k",))
    ndm_c = fit_rates(pdp, L, pd_tr, k=ndm["k"], a=0.0, c=1.0, free=("c",))
    print(f"  NDM (a = 0): AD k={ndm['k']:.4f} | PD clock c={ndm_c['c']:.4f}")
    m = FORECAST_SCANS
    val_f = [pdp[i] for i in pd_va if len(pdp[i]["times"]) > m]
    lam_scores, lam = {}, None
    if len(val_f) >= MIN_CELL:
        rest_v = restart(val_f, m)
        for v in LAM_GRID:
            cs = fit_patient_clock(val_f, L, adf["k"], adf["a"], clk["c"], v, m)
            pp = per_patient(evaluate(rest_v, L, adf["k"], adf["a"], cs), len(val_f))
            lam_scores[str(v)] = float(pp["hm"].sum() / pp["n"].sum())
        lam = min(LAM_GRID, key=lambda v: lam_scores[str(v)])
        print(f"  per-patient clock ridge lam chosen on PD val ({len(val_f)} patients): {lam}")
        if lam in (LAM_GRID[0], LAM_GRID[-1]):
            print(f"  [WARNING] lam sits at the edge of the registered grid, so the per-patient arm may be degenerate")
    else:
        print(f"  per-patient clock skipped: PD val has <{MIN_CELL} patients with >{m} scans")
    print(f"\n[a/k BOOTSTRAP] {args.n_refit} warm-started refits per cohort on its train split")
    ratios = {"AD": ratio_ci(ad, L, ad_tr, adf, args.n_refit), "PD": ratio_ci(pdp, L, pd_tr, pdf, args.n_refit)}
    for key, val in ratios.items():
        print(f"  {key}: a/k={val['a_over_k']:.4f} CI={val['ci']}")
    test = [pdp[i] for i in pd_te]
    ka = (adf["k"], adf["a"])
    cond = {"persistence": None}
    cond["zero_shot"] = summarize(per_patient(evaluate(test, L, *ka), len(test)))
    pp_clock = per_patient(evaluate(test, L, *ka, clk["c"]), len(test))
    pp_refit = per_patient(evaluate(test, L, pdf["k"], pdf["a"]), len(test))
    cond["clock_only"] = summarize(pp_clock)
    cond["pd_refit"] = summarize(pp_refit)
    cond["ndm_zero_shot"] = summarize(per_patient(evaluate(test, L, ndm["k"], 0.0), len(test)))
    pp_ndm = per_patient(evaluate(test, L, ndm["k"], 0.0, ndm_c["c"]), len(test))
    cond["ndm_clock"] = summarize(pp_ndm)
    network = paired_diff(pp_clock, pp_ndm)
    shared = shared_stats(pp_clock, pp_refit, e_floor=cal["e_floor"] if cal else 0.0)
    cond["zero_shot_all_pd"] = summarize(per_patient(evaluate(pdp, L, *ka), len(pdp)))
    test_f = [p for p in test if len(p["times"]) > m]
    if lam is not None and len(test_f) >= MIN_CELL:
        cs = fit_patient_clock(test_f, L, *ka, clk["c"], lam, m)
        rest_t = restart(test_f, m)
        cond["patient_clock_forecast"] = summarize(per_patient(evaluate(rest_t, L, *ka, cs), len(test_f)))
        cond["clock_only_forecast_subset"] = summarize(per_patient(evaluate(rest_t, L, *ka, clk["c"]), len(test_f)))
    ad_test = [ad[i] for i in ad_te]
    cond["ad_indomain"] = summarize(per_patient(evaluate(ad_test, L, *ka), len(ad_test)))
    base = cond["clock_only"]
    cond["persistence"] = {key: base[key] for key in ("n_patients", "n_points")} if not base.get("suppressed") else base
    if not base.get("suppressed"):
        cond["persistence"].update({"huber_model": base["huber_persistence"], "huber_persistence": base["huber_persistence"],
                                    "improvement": 0.0, "improvement_ci": [0.0, 0.0], "r_change": None, "r_change_ci": None})
    labels = {}
    for name in ("clock_only", "zero_shot", "zero_shot_all_pd", "patient_clock_forecast", "ndm_zero_shot", "ndm_clock"):
        s = cond.get(name)
        if s and not s.get("suppressed"):
            labels[name] = classify(s["improvement"], s["improvement_ci"][0])
    print(f"\n[NULLS] {args.n_null} degree/strength-preserving shuffles, each with its own AD k,a refit, then c on PD train")
    rng = np.random.RandomState(NULL_SEED)
    nulls = []
    for j in range(args.n_null):
        wn, sc = shuffle_connectome(W, rng)
        res = null_trial(ad, pdp, laplacian(wn), ad_tr, pd_tr, test)
        res["strength_corr"] = sc
        nulls.append(res)
        print(f"  null {j + 1}/{args.n_null}: improvement={100 * res['improvement']:+.2f}% r={res['r_change']:.3f} strength corr={sc:.3f}")
    real_imp = base.get("improvement", float("nan"))
    ni = np.array([v["improvement"] for v in nulls])
    p = float((1 + (ni >= real_imp).sum()) / (1 + len(ni))) if len(ni) else None
    for key, val in SKIPPED.items():
        print(f"  [{key}] {val}")
    print("\n[TRANSFER RESULTS -- PD test, t>0 only, paired patient bootstrap B=2000 seed 42]")
    print(f"  {'condition':<30} {'n_pat':>5} {'n_pts':>6} {'Huber':>10} {'vs pers':>9}  95% CI  r(change) [95% CI]")
    for name, s in cond.items():
        show(name, s, labels.get(name))
    crit = f"statistic {stat}, margin {margin}" if stat is not None and margin is not None else "no shared-rule criterion registered"
    print(f"\n[SHARED-RULE STATISTICS -- clock_only vs pd_refit on PD test, same resamples; {crit}]")
    for v in shared_lines(shared):
        print(f"  {v}")
    print("\n[GROWTH TERM -- clock_only minus ndm_clock on PD test, same resamples; reported, not part of the verdict]")
    print("  suppressed" if network.get("suppressed") else
          f"  {100 * network['diff']:+.2f} points [{100 * network['diff_ci'][0]:+.2f}, {100 * network['diff_ci'][1]:+.2f}]")
    primary = labels.get(PRIMARY, "none")
    if not base.get("suppressed"):
        pl.check_beats_persistence_margin(base["huber_model"], base["huber_persistence"], pl.PD_MARGIN_FRAC, "clock-only", "AD->PD transfer")
    controls = []
    hc_file = pl.REAL_DIR / HC_PPMI_NAME
    if args.pd_source in PD_FILES and hc_file.exists():
        controls = load_ppmi(hc_file, gt["region_order"], "PPMI healthy controls (signal noise floor)")
    r_sig = ((cal["report"].get("signal") or {}).get("r")) if cal else None
    stest = signal_test(pdp, pd_tr, controls, r=r_sig)
    final = verdict(primary, shared, signal_ok=stest["ok"], stat=stat, margin=margin)
    print("\n[SIGNAL TEST -- PD train only; registered rule: size on unclipped u = -w/3 against healthy controls, and direction]")
    if stest.get("suppressed"):
        print(f"  PD train has fewer than {MIN_CELL} patients: suppressed")
    else:
        size = (f"size ratio {stest['size_ratio']:.3f} vs r {r_sig} ({stest['n_controls']} controls, gaps up to {stest['median_gap']:.2f} y)"
                if stest["size_run"] else f"size test not run: {stest['n_controls']} controls (< {stest['min_controls']}); direction decides")
        print(f"  {size}; burden slope {stest['slope_mean']:+.4f}/yr CI [{stest['slope_ci'][0]:+.4f}, {stest['slope_ci'][1]:+.4f}]; "
              f"signal ok: {stest['ok'] if r_sig is not None else 'not registered (no signal r in the calibration report)'}")
    print(f"\n[PRE-REGISTERED VERDICT] primary={PRIMARY}: gate {primary.upper()} -> {final.upper()} "
          f"(AD in-domain reference {100 * pl.AD_INDOMAIN_REF:.1f}%, reference only)")
    print(f"  meaning: {VERDICTS.get(final, 'gate passed; rule identity is not assessed without a registered criterion')}")
    claim = cal["report"].get("claim") if cal and final == "shared rule supported" else None
    if claim:
        print(f"  claim: {claim}")
    summary = {
        "primary_condition": PRIMARY, "primary_label": primary, "gate_label": primary, "verdict": final,
        "signal_test": stest,
        "shared_rule": {"statistic": stat, "margin": margin, "e_floor": shared.get("E_floor"), "signal_ok": stest["ok"],
                        "calibration": Path(cal["path"]).name if cal else None, "claim": claim},
        "labels": labels, "conditions": cond,
        "fits": {"ad": adf, "pd_refit": pdf, "clock": clk, "lam": lam, "lam_at_edge": lam is not None and lam in (LAM_GRID[0], LAM_GRID[-1]), "lam_scores_val": lam_scores},
        "ratios": ratios, "signal": sig, "skipped": SKIPPED, "shared": shared,
        "ndm": {"ad_k": ndm["k"], "pd_c": ndm_c["c"], "clock_minus_ndm": network},
        "nulls": {"n_null": len(nulls), "real_improvement": real_imp, "p": p, "trials": nulls,
                  "improvement_range": [float(ni.min()), float(np.median(ni)), float(ni.max())] if len(ni) else None,
                  "mean_strength_corr": float(np.mean([v["strength_corr"] for v in nulls])) if nulls else None},
        "prereg": {key: spec[key] for key in ("margin_frac", "primary_condition", "ad_source", "pd_source", "n_null", "n_refit")},
    }
    write_summary(summary, results_dir)
    print(f"\n[RESULTS] wrote {results_dir / 'summary.json'} and summary.md (aggregates only)")
    return 0


def self_test():
    from prep_oasis import REGION_ORDER
    print("# SELF-TEST -- synthetic only, no real file is read")
    rng = np.random.RandomState(7)
    ids = [f"PPMI{3000 + i}" for i in range(33)]
    rows = []
    for i, pid in enumerate(ids):
        nt = 1 if i >= 30 else 2 + i % 3
        base = rng.normal(-0.5, 1.0, len(REGION_ORDER))
        for t in range(nt):
            rows.append([pid, float(t)] + list(base - 0.1 * t + rng.normal(0, 0.1, len(REGION_ORDER))))
    with tempfile.TemporaryDirectory(prefix="transfer_selftest_") as tmp:
        path = Path(tmp) / PPMI_PD_NAME
        pd.DataFrame(rows, columns=["patient_id", "time_years"] + REGION_ORDER).sample(frac=1, random_state=1).to_csv(path, index=False)
        buf = StringIO()
        with redirect_stdout(buf):
            pts = load_ppmi(path, REGION_ORDER)
        text = buf.getvalue()
    sys.stdout.write(text)
    assert len(pts) == 30, "single-scan patients not dropped"
    assert all((np.diff(p["times"]) > 0).all() for p in pts), "times not sorted"
    vals = np.concatenate([p["values"] for p in pts])
    assert vals.shape[1] == 82 and vals.min() >= 0.0 and vals.max() <= 1.0, "burden outside [0, 1]"
    assert not any(pid in text for pid in ids) and re.search(r"PPMI\d+", text) is None, "an id reached stdout"
    print(f"[SELF-TEST] PASSED: {len(pts)} patients loaded, burden in [0, 1], no id in output")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    if ap.parse_args().self_test:
        sys.exit(self_test())
