import json
import os
import re
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import spearmanr
import pipeline as pl
import transfer as tf
from check_paste import ID_PATTERNS, scan

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "baseline"
TOL = 1e-9


def quiet(fn, *a, **kw):
    with redirect_stdout(StringIO()):
        return fn(*a, **kw)


def data():
    gt, W, L, ad, pdp, _, _ = quiet(pl.load_and_validate, "synthetic")
    return gt, W, L, ad, pdp


def close(x, y):
    return abs(x - y) <= TOL * max(1.0, abs(y))


def simulate(L, gt, k, a, cs, times, noise, seed):
    rng = np.random.RandomState(seed)
    seeds = [gt["region_order"].index(r) for r in gt["AD"]["seeds"]]
    out = []
    for i, c in enumerate(cs):
        x0 = np.zeros(82)
        x0[seeds] = np.clip(rng.normal(0.3, 0.05), 0.05, 0.6)
        sol = solve_ivp(lambda t, x: c * (-k * (L @ x) + a * x * (1 - x)), (0, times[-1]), x0, t_eval=times, rtol=1e-10, atol=1e-12)
        v = sol.y.T if noise == 0 else np.clip(sol.y.T + rng.normal(0, noise, sol.y.T.shape), 0, 1)
        out.append({"patient_id": f"GEN_{i}", "times": np.array(times, dtype=np.float64), "values": v})
    return out


def test_c_identity():
    gt, W, L, ad, pdp = data()
    base = json.loads((BASELINE / "baseline.json").read_text())
    tr, te = np.array(base["split"]["train"]), np.array(base["split"]["test"])
    worst = 0.0
    for name, pts in (("AD", ad), ("PD", pdp)):
        for c in (None, 1.0):
            for key, fn in (("ndm", pl.fit_ndm), ("fkpp", pl.fit_fkpp)):
                got = quiet(fn, pts, L, tr, te, name, c=c)
                if name == "AD" and c is None and key == "fkpp":
                    live_h = got[4]
                for g, b in zip(got, base[name][key]):
                    assert close(g, b), f"{name} {key} c={c}: {g!r} != {b!r}"
                    worst = max(worst, abs(g - b))
    fr = quiet(tf.fit_rates, ad, L, tr)
    assert close(fr["k"], base["AD"]["fkpp"][0]) and close(fr["a"], base["AD"]["fkpp"][1]), "transfer.fit_rates != fit_fkpp"
    fr1 = quiet(tf.fit_rates, ad, L, tr, c=1.0, free=("k", "a"))
    assert close(fr1["k"], base["AD"]["fkpp"][0]) and close(fr1["a"], base["AD"]["fkpp"][1]), "fit_rates c=1 != fit_fkpp"
    pp = tf.per_patient(tf.evaluate([ad[i] for i in te], L, fr["k"], fr["a"]), len(te))
    agg = pp["hm"].sum() / pp["n"].sum()
    assert abs(agg - live_h) <= TOL * live_h, f"evaluate t>0 Huber {agg!r} != {live_h!r}"
    return f"8 pipeline fits (c=None and c=1.0) + fit_rates + evaluate match baseline; max abs diff {worst:.1e}"


def test_c_recovery():
    gt, W, L, ad, pdp = data()
    k, a = gt["AD"]["k"], gt["AD"]["a"]
    times = [0.0, 1.0, 2.0, 3.0]
    clean = simulate(L, gt, k, a, [2.5] * 40, times, 0.0, 1)
    rng = np.random.RandomState(1)
    noisy = [dict(p, values=p["values"] + rng.normal(0, 0.02, p["values"].shape)) for p in clean]
    clipped = [dict(p, values=np.clip(p["values"], 0, 1)) for p in noisy]
    got = {}
    for name, pts in (("clean", clean), ("noise", noisy), ("noise+clip", clipped)):
        got[name] = quiet(tf.fit_rates, pts, L, np.arange(40), k=k, a=a, c=1.0, free=("c",), n_epochs=300)["c"]
    assert abs(got["clean"] - 2.5) / 2.5 < 0.01, f"noise-free cohort c {got['clean']:.4f} vs 2.5"
    assert abs(got["noise"] - 2.5) / 2.5 < 0.05, f"noisy (unclipped) cohort c {got['noise']:.4f} vs 2.5"
    rng = np.random.RandomState(2)
    cs = np.exp(rng.normal(np.log(1.5), 0.4, 60))
    pts = simulate(L, gt, k, a, cs, times, 0.02, 3)
    est = quiet(tf.fit_patient_clock, pts, L, k, a, 1.5, 0.0, 4, n_epochs=300)
    rho = spearmanr(cs, est).correlation
    assert rho > 0.8, f"per-patient Spearman {rho:.3f}"
    return (f"c true 2.5: clean {got['clean']:.4f}, noise {got['noise']:.4f}; per-patient Spearman {rho:.3f} (n=60). "
            f"KNOWN BIAS (reported, not asserted): noise clipped at 0 gives {got['noise+clip']:.4f}")


def test_null_worse():
    gt, W, L, ad, pdp = data()
    ad_tr, _, _ = pl.patient_split(len(ad))
    pd_tr, _, pd_te = pl.patient_split(len(pdp))
    test = [pdp[i] for i in pd_te]
    real = quiet(tf.null_trial, ad, pdp, L, ad_tr, pd_tr, test, n_epochs=200)
    rng = np.random.RandomState(tf.NULL_SEED)
    nulls = []
    for _ in range(3):
        wn, sc = tf.shuffle_connectome(W, rng)
        nulls.append(quiet(tf.null_trial, ad, pdp, tf.laplacian(wn), ad_tr, pd_tr, test, n_epochs=200)["improvement"])
    assert real["improvement"] > max(nulls), f"real {real['improvement']:.4f} vs nulls {nulls}"
    return f"real {100 * real['improvement']:+.2f}% > nulls {[round(100 * v, 2) for v in nulls]} (each null refit AD k,a; strength corr last {sc:.3f})"


def huber_np(d, delta=0.03):
    d = np.abs(d)
    return np.where(d <= delta, 0.5 * d * d, delta * (d - 0.5 * delta))


def test_patient_clock_restart():
    gt, W, L, ad, pdp = data()
    k, a = gt["AD"]["k"], gt["AD"]["a"]
    m = tf.FORECAST_SCANS
    rng = np.random.RandomState(4)
    cs = np.exp(rng.normal(np.log(1.5), 0.4, 40))
    pts = simulate(L, gt, k, a, cs, [0.0, 1.0, 2.0, 3.0], 0.0, 6)
    rest = tf.restart(pts, m)
    assert all(len(r["times"]) == len(p["times"]) - m + 1 for r, p in zip(rest, pts)), "restart kept the wrong scans"
    assert all((r["values"][0] == p["values"][m - 1]).all() for r, p in zip(rest, pts)), "restart does not begin at the last observed scan"
    zero = tf.per_patient(tf.evaluate(rest, L, k, a, np.ones(40)), 40)
    by_hand = sum(huber_np(p["values"][m - 1] - p["values"][j]).sum() for p in pts for j in range(m, len(p["times"])))
    assert abs(zero["hp"].sum() - by_hand) <= 1e-9 * max(1.0, by_hand), "persistence is not the last observed scan carried forward"
    assert int(zero["nr"].sum()) == 40 * (len(pts[0]["times"]) - m), "wrong number of scored scans"
    est = quiet(tf.fit_patient_clock, pts, L, k, a, 1.5, 0.0, m, n_epochs=300)
    clocked = tf.summarize(tf.per_patient(tf.evaluate(rest, L, k, a, est), 40))
    fixed = tf.summarize(tf.per_patient(tf.evaluate(rest, L, k, a, np.ones(40) * 1.5), 40))
    assert clocked["improvement"] > 0.5 and clocked["improvement"] > fixed["improvement"], f"{clocked['improvement']:.3f} vs {fixed['improvement']:.3f}"
    return f"persistence = last scan carried forward (by hand); planted per-patient speeds beat it {100 * clocked['improvement']:.1f}% vs {100 * fixed['improvement']:.1f}% with one shared speed"


def test_prep_manifests():
    import hashlib
    from argparse import Namespace
    import pandas as pd
    import prep_oasis
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "in.csv"
        src.write_text("a,b\n1,2\n")
        out = tmp / "Ad_atrophy_ADNI.csv"
        pd.DataFrame({"patient_id": ["x", "x", "y"], "time_years": [0.0, 1.0, 0.0]}).to_csv(out, index=False)
        mp = prep_oasis.write_manifest(out, "prep_adni.py", {"covariates": ["age_at_scan", "sex"], "icv": False}, [src])
        m = json.loads(mp.read_text())
        assert m["output_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest() and m["inputs"] == {"in.csv": hashlib.sha256(src.read_bytes()).hexdigest()}
        assert (m["output_rows"], m["output_patients"]) == (3, 2) and m["options"]["icv"] is False
        for name, covs, icv in ((tf.PPMI_PD_NAME, ["age_at_scan", "sex"], False),):
            p = tmp / name
            pd.DataFrame({"patient_id": ["z"], "time_years": [0.0]}).to_csv(p, index=False)
            prep_oasis.write_manifest(p, "prep_ppmi.py", {"covariates": covs, "icv": icv}, [src])
        (tmp / "connectome_82region.csv").write_text("stub\n")
        args = Namespace(ad_source="adni", pd_source="ppmi", n_null=1, n_refit=1, calibration=stub_calibration(tmp))
        old_dir, old_git = pl.REAL_DIR, tf.git_rule_problems
        pl.REAL_DIR, tf.git_rule_problems = tmp, lambda *a, **kw: []
        try:
            reg = tmp / "prereg.json"
            spec = tf.prereg_spec(args)
            assert spec["prep_manifests"]["ad"]["options"]["covariates"] == ["age_at_scan", "sex"] and spec["pd_max_years"] is None
            assert quiet(tf.write_prereg, spec, reg) == 0 and quiet(tf.gate, spec, reg)
            (tmp / (tf.PPMI_PD_NAME + ".manifest.json")).unlink()
            missing = tf.prereg_spec(args)
            assert quiet(tf.write_prereg, missing, tmp / "other.json") == 1 and not quiet(tf.gate, missing, reg), "missing manifest accepted"
            prep_oasis.write_manifest(tmp / tf.PPMI_PD_NAME, "prep_ppmi.py", {"covariates": ["age_at_visit_baseline", "sex"], "icv": False}, [src])
            assert not quiet(tf.gate, tf.prereg_spec(args), reg), "gate passed after the PD covariate convention changed"
            prep_oasis.write_manifest(tmp / tf.PPMI_PD_NAME, "prep_ppmi.py", {"covariates": ["age_at_scan", "sex", "icv"], "icv": True}, [src])
            assert quiet(tf.write_prereg, tf.prereg_spec(args), tmp / "icv.json") == 1, "an --icv build was registrable"
            prep_oasis.write_manifest(tmp / tf.PPMI_PD_NAME, "prep_ppmi.py", {"covariates": ["age_at_scan", "sex"], "icv": False}, [src])
            assert quiet(tf.write_prereg, tf.prereg_spec(args), tmp / "again.json") == 0
            with open(out, "a") as f:
                f.write("z,2.0\n")
            probs = tf.registration_problems(tf.prereg_spec(args))
            assert any("ad file changed after its prep manifest" in q for q in probs), probs
            (tmp / "connectome_82region.csv").unlink()
            assert "input file missing: connectome" in tf.registration_problems(tf.prereg_spec(args))
        finally:
            pl.REAL_DIR, tf.git_rule_problems = old_dir, old_git
    return ("manifest hashes match the files; rule file records covariates and icv; refuses missing manifest, changed convention, "
            "--icv, a data file changed after its manifest, and a missing input file")


def stub_calibration(tmp, **change):
    """A final calibration report that chose G at margin 0.03, with the current code hashes (test only)."""
    rep = dict({"status": "final", "chosen": {"statistic": "G", "margin": 0.03}, "e_floor": 0.01, "params_sha256": "p" * 64,
                "code_sha256": tf.code_sha256(), "claim": "stub claim", "plain_result": None, "signal": {"r": 1.2}}, **change)
    path = Path(tmp) / "calibration_report.json"
    path.write_text(json.dumps(rep))
    return path


def test_shared_stats():
    rng = np.random.RandomState(7)
    n = 40
    hp = rng.uniform(1.0, 2.0, n)
    pp_c = {key: rng.uniform(0.5, 1.0, n) for key in tf.STATS}
    pp_c.update(hp=hp, hm=hp * rng.uniform(0.2, 0.5, n), nr=np.full(n, 3.0), n=np.full(n, 246.0))
    pp_r = dict(pp_c, hm=hp * rng.uniform(0.1, 0.4, n))
    s = tf.shared_stats(pp_c, pp_r)
    ic = (hp.sum() - pp_c["hm"].sum()) / hp.sum()
    ir = (hp.sum() - pp_r["hm"].sum()) / hp.sum()
    g_def = (pp_c["hm"].sum() / pp_c["n"].sum() - pp_r["hm"].sum() / pp_r["n"].sum()) / (hp.sum() / pp_c["n"].sum())
    assert abs(s["G"] - g_def) < 1e-12 and abs(s["G"] - (ir - ic)) < 1e-12, "G is not (H_clock - H_refit) / H_persistence = I_refit - I_clock"
    assert abs(s["E"] - ic / ir) < 1e-12, "E is not I_clock / I_refit"
    sc, sr = tf.summarize(pp_c), tf.summarize(pp_r)
    assert s["I_clock"] == sc["improvement"] and s["I_clock_ci"] == sc["improvement_ci"], "I_clock resamples differ from summarize"
    assert s["I_refit"] == sr["improvement"] and s["I_refit_ci"] == sr["improvement_ci"], "I_refit resamples differ from summarize"
    f = tf.shared_stats(pp_c, pp_r, e_floor=s["I_refit_ci"][0] + 1e-9)
    assert not f["E_computed"] and f["E"] is None and f["G"] == s["G"], "E computed at its floor, or G changed"
    try:
        tf.shared_stats(pp_c, dict(pp_r, hp=hp * 1.01))
        raise AssertionError("mismatched persistence error accepted")
    except ValueError:
        pass
    few = {key: val[:5] for key, val in pp_c.items()}
    assert tf.shared_stats(few, few).get("suppressed"), "a cell under MIN_CELL was not suppressed"
    return (f"G = I_refit - I_clock = {s['G']:+.4f} [{s['G_ci'][0]:+.4f}, {s['G_ci'][1]:+.4f}], E = {s['E']:.4f}; "
            f"same resamples as summarize; E withheld at its floor; mismatched arms refused; <{tf.MIN_CELL} suppressed")


def test_verdict():
    s = lambda g, e=None: {"G_ci": list(g), "E_ci": None if e is None else list(e), "E_computed": e is not None}
    v = tf.verdict
    cases = [
        (v("transfer", s((0.0, 0.01)), signal_ok=False, stat="G", margin=0.03), "inconclusive (signal)"),
        (v("none", s((0.0, 0.01)), signal_ok=False, stat="G", margin=0.03), "inconclusive (signal)"),
        (v("none", s((0.0, 0.01)), stat="G", margin=0.03), "no transfer"),
        (v("partial", s((0.0, 0.01)), stat="G", margin=0.03), "partial transfer"),
        (v("partial", s((0.10, 0.20)), stat="G", margin=0.03), "partial transfer"),
        (v("transfer", s((0.0, 0.01))), tf.NOT_REGISTERED),
        (v("transfer", s((-0.01, 0.029)), stat="G", margin=0.03), "shared rule supported"),
        (v("transfer", s((-0.01, 0.03)), stat="G", margin=0.03), "inconclusive (interval)"),
        (v("transfer", s((0.031, 0.09)), stat="G", margin=0.03), "useful but rule differs"),
        (v("transfer", s((0.03, 0.09)), stat="G", margin=0.03), "inconclusive (interval)"),
        (v("transfer", s((0.01, 0.05)), stat="G", margin=0.03), "inconclusive (interval)"),
        (v("transfer", s((0, 0), (0.91, 1.02)), stat="E", margin=0.90), "shared rule supported"),
        (v("transfer", s((0, 0), (0.90, 1.02)), stat="E", margin=0.90), "inconclusive (interval)"),
        (v("transfer", s((0, 0), (0.70, 0.89)), stat="E", margin=0.90), "useful but rule differs"),
        (v("transfer", s((0, 0), (0.85, 0.95)), stat="E", margin=0.90), "inconclusive (interval)"),
        (v("transfer", s((-0.01, 0.0)), stat="E", margin=0.90), "inconclusive (interval)"),
        (v("transfer", {"suppressed": True}, stat="G", margin=0.03), "inconclusive (interval)"),
    ]
    bad = [(i, got, want) for i, (got, want) in enumerate(cases) if got != want]
    assert not bad, f"verdict mismatches: {bad}"
    for args in (("weird", s((0, 0))), ("transfer", s((0, 0)), None, "H", 0.1)):
        try:
            v(*args)
            raise AssertionError(f"accepted {args}")
        except ValueError:
            pass
    assert tf.load_calibration(None) is None
    with tempfile.TemporaryDirectory() as tmp:
        c = tf.load_calibration(stub_calibration(tmp))
        assert (c["statistic"], c["margin"], c["e_floor"]) == ("G", 0.03, 0.01)
        assert tf.load_calibration(stub_calibration(tmp, chosen=None))["statistic"] is None
    return (f"{len(cases)} cases: signal first, none -> no transfer, partial -> partial transfer, ties -> inconclusive, "
            f"both directions for G and E, E withheld -> inconclusive, unknown labels refused")


def test_registration_requirements():
    import pandas as pd
    import prep_oasis
    syn = tf.prereg_spec(Namespace(ad_source="synthetic", pd_source="synthetic", n_null=1, n_refit=1))
    assert tf.registration_problems(syn) == [] and syn["shared_rule"] is None and syn["signal_criterion"] is None
    assert "gate_rule" in syn and "rule" not in syn and syn["verdicts"] == tf.VERDICTS
    old_dir = pl.REAL_DIR
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "in.csv"
        src.write_text("a,b\n1,2\n")
        for name, script in (("Ad_atrophy_ADNI.csv", "prep_adni.py"), (tf.PPMI_PD_NAME, "prep_ppmi.py")):
            pd.DataFrame({"patient_id": ["x"], "time_years": [0.0]}).to_csv(tmp / name, index=False)
            prep_oasis.write_manifest(tmp / name, script, {"covariates": ["age_at_scan", "sex"], "icv": False}, [src])
        (tmp / "connectome_82region.csv").write_text("stub\n")
        cal = stub_calibration(tmp, signal=None)
        old_git = tf.git_rule_problems
        pl.REAL_DIR, tf.git_rule_problems = tmp, lambda *a, **kw: []
        try:
            args = lambda path=cal: Namespace(ad_source="adni", pd_source="ppmi", n_null=1, n_refit=1, calibration=path)
            probs = lambda: tf.registration_problems(tf.prereg_spec(args()))
            assert tf.registration_problems(tf.prereg_spec(args(None))) == ["no calibration report given (--calibration)", "no signal criterion registered yet"]
            assert probs() == ["no signal criterion registered yet"], probs()
            for change, want in ((dict(status="placeholder"), "is 'placeholder', not 'final'"),
                                 (dict(code_sha256=dict(tf.code_sha256(), **{"transfer.py": "0" * 64})), "calibration is stale"),
                                 (dict(chosen=None, plain_result="cannot separate"), "chose no statistic and margin")):
                stub_calibration(tmp, **change)
                assert any(want in p for p in probs()), f"not refused: {want}"
            stub_calibration(tmp, signal=None)
            spec = tf.prereg_spec(args())
            assert (spec["shared_rule"]["statistic"], spec["shared_rule"]["margin"], spec["shared_rule"]["e_floor"]) == ("G", 0.03, 0.01)
            reg = tmp / "prereg.json"
            assert quiet(tf.write_prereg, spec, reg) == 1 and not reg.exists(), "registered without a signal criterion"
            stub_calibration(tmp)
            spec = tf.prereg_spec(args())
            assert spec["signal_criterion"]["r"] == 1.2 and spec["signal_criterion"]["size_scale"].startswith("unclipped")
            assert quiet(tf.write_prereg, spec, reg) == 0 and quiet(tf.gate, spec, reg), "a complete real spec was refused"
            stub_calibration(tmp, e_floor=0.02)
            assert "shared_rule" in tf.mismatched_keys(tf.prereg_spec(args()), json.loads(reg.read_text()))
            assert not quiet(tf.gate, tf.prereg_spec(args()), reg), "gate passed after the calibration report changed"
            stub_calibration(tmp, signal=None)
            assert not quiet(tf.gate, tf.prereg_spec(args()), reg), "gate passed with the signal criterion removed"
            stub_calibration(tmp)
            tf.git_rule_problems = old_git
            assert not quiet(tf.gate, tf.prereg_spec(args()), reg), "real-data gate passed with the rule file outside the repository"
        finally:
            pl.REAL_DIR, tf.git_rule_problems = old_dir, old_git
    return ("synthetic needs no calibration; real refuses without a report, a final status, a chosen margin, current code "
            "and a signal criterion; a changed report fails the gate")


def test_classify():
    m = pl.PD_MARGIN_FRAC
    cases = [((m, 0.001), "transfer"), ((0.05, 0.01), "transfer"), ((m - 1e-9, 0.001), "partial"), ((0.01, 0.0), "none"),
             ((0.05, 0.0), "none"), ((0.05, -0.01), "none"), ((-0.01, -0.03), "none"), ((0.001, 1e-6), "partial")]
    for (imp, lo), want in cases:
        assert tf.classify(imp, lo) == want, f"classify({imp}, {lo}) = {tf.classify(imp, lo)} != {want}"
    return f"{len(cases)} boundary cases"


def test_gate():
    args = Namespace(ad_source="synthetic", pd_source="synthetic", n_null=2, n_refit=3)
    spec = tf.prereg_spec(args)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "prereg.json"
        assert not quiet(tf.gate, spec, p), "gate passed with no prereg.json"
        assert quiet(tf.write_prereg, spec, p) == 0
        assert quiet(tf.gate, spec, p), "gate refused a matching prereg.json"
        reg = json.loads(p.read_text())
        assert reg["margin_frac"] == 0.02 and reg["primary_condition"] == "clock_only"
        assert reg["ad_indomain_reference"] == {"value": 0.035, "note": "reference only, not a threshold"}
        assert "clinical" not in reg and reg["split_fractions"] == {"ad": [0.7, 0.15], "pd": [0.7, 0.15]}
        changes = (("margin_frac", 0.03), ("n_null", 5), ("seed", 1), ("primary_condition", "zero_shot"), ("split_fractions", {"ad": [0.7, 0.15], "pd": [0.4, 0.2]}),
                   ("pd_max_years", 3.0), ("gate_rule", {"transfer": "any gain"}), ("verdicts", {}), ("verdict_order", "gate first"),
                   ("shared_rule", {"statistic": "G", "margin": 0.5}), ("signal_criterion", "any"), ("constants", {}),
                   ("library_versions", {}), ("code_sha256", {}), ("data_sha256", {}), ("comparisons", []))
        for key, val in changes:
            bad = dict(reg, **{key: val})
            p.write_text(json.dumps(bad))
            assert not quiet(tf.gate, spec, p), f"gate passed with changed {key}"
        before = p.read_text()
        assert quiet(tf.write_prereg, spec, p) == 1 and p.read_text() == before, "prereg.json overwritten"
    assert reg["pd_max_years"] is None and reg["prep_manifests"] is None, "synthetic spec should record no max years and no manifests"
    assert reg["code_sha256"] == tf.code_sha256() and all(reg["data_sha256"].values()) and reg["constants"]["huber_delta"] == pl.HUBER_DELTA
    return f"refuses missing, refuses {len(changes)} single-field changes, never overwrites, accepts match"


def test_rule_file_tracking():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        repo, remote = tmp / "repo", tmp / "remote.git"
        repo.mkdir()
        git = lambda *a, cwd=repo: subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *a],
                                                  cwd=cwd, capture_output=True, text=True, check=True)
        git("init", "-q")
        (repo / "a.py").write_text("x = 1\n")
        git("add", "a.py")
        git("commit", "-q", "-m", "code")
        rule = repo / "prereg" / "prereg.json"
        rule.parent.mkdir()
        rule.write_text("{}\n")
        probs = lambda path=rule: tf.git_rule_problems(path, files=("a.py",), cwd=repo)
        assert probs() == ["the rule file is not committed"], probs()
        git("add", "prereg/prereg.json")
        git("commit", "-q", "-m", "rule")
        assert any("no remote-tracking branch" in q for q in probs()), probs()
        git("init", "-q", "--bare", str(remote), cwd=tmp)
        git("remote", "add", "origin", str(remote))
        git("push", "-q", "origin", "HEAD:refs/heads/main")
        git("fetch", "-q", "origin")
        assert probs() == [], probs()
        rule.write_text('{"changed": 1}\n')
        assert probs() == ["the rule file differs from its committed version"], probs()
        git("checkout", "-q", "--", "prereg/prereg.json")
        (repo / "a.py").write_text("x = 2\n")
        assert probs() == ["uncommitted changes to a.py"], probs()
        outside = tmp / "prereg.json"
        outside.write_text("{}\n")
        assert "outside the repository" in probs(outside)[0]
    return "refuses an untracked, unpushed, edited or outside rule file and uncommitted analysis code; accepts committed and pushed"


def test_hc_source():
    import pandas as pd
    import prep_oasis
    gt, *_ = data()
    order = gt["region_order"]
    rng = np.random.RandomState(5)
    rows = [dict({"patient_id": f"HCT_{j:02d}", "time_years": t}, **dict(zip(order, rng.normal(-0.5, 1.0, 82)))) for j in range(12) for t in (0.0, 1.0)]
    df = pd.DataFrame(rows)
    old_dir = pl.REAL_DIR
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "in.csv"
        src.write_text("a,b\n1,2\n")
        df.to_csv(tmp / tf.PPMI_PD_NAME, index=False)
        df.assign(**{order[0]: df[order[0]] + 0.1}).to_csv(tmp / tf.HC_PPMI_NAME, index=False)
        for name in (tf.PPMI_PD_NAME, tf.HC_PPMI_NAME):
            prep_oasis.write_manifest(tmp / name, "prep_ppmi.py", {"covariates": ["age_at_scan", "sex"], "icv": False}, [src])
        a = quiet(tf.load_ppmi, tmp / tf.HC_PPMI_NAME, order, tf.PD_LABELS["ppmi-hc"])
        w = df.assign(**{order[0]: df[order[0]] + 0.1})[order].to_numpy()[:2]
        assert len(a) == 12 and np.allclose(a[0]["values"], np.clip(-w, 0, pl.Z_CAP) / pl.Z_CAP), "control file not converted like PD"
        pl.REAL_DIR = tmp
        try:
            assert tf.input_files("adni", "ppmi-hc")["pd"].name == tf.HC_PPMI_NAME
            spec = lambda pd_src: tf.prereg_spec(Namespace(ad_source="adni", pd_source=pd_src, n_null=1, n_refit=1))
            hc, pdx = spec("ppmi-hc"), spec("ppmi")
            assert hc["prep_manifests"]["pd"]["output_sha256"] == hc["data_sha256"]["pd"] == prep_oasis.file_sha256(tmp / tf.HC_PPMI_NAME)
            assert hc["data_sha256"]["pd"] != pdx["data_sha256"]["pd"] and tf.mismatched_keys(hc, json.loads(json.dumps(pdx))), \
                "the control run would pass the PD rule file's gate"
        finally:
            pl.REAL_DIR = old_dir
    return "ppmi-hc loads the control export with the PD transform; its manifest and data hash are its own, so it needs its own rule file"


def fake_cohort(rng, n, w_mean, slope, noise_w=0.06, scans=4):
    """Fake w-score cohort: per-region level ~ N(w_mean, 0.3), w falls by `slope` per year, noise in w.
    Returns x = clip(-w, 0, 3) / 3 and the unclipped u = -w / 3."""
    t = np.arange(scans, dtype=float)
    out = []
    for i in range(n):
        level = rng.normal(w_mean, 0.3, 82)
        w = level[None, :] - slope * t[:, None] + rng.normal(0, noise_w, (scans, 82))
        out.append({"patient_id": f"FAKE_{i}", "times": t, "values": np.clip(-w, 0, pl.Z_CAP) / pl.Z_CAP, "u": -w / pl.Z_CAP})
    return out


def test_signal_test():
    rng = np.random.RandomState(11)
    n_pd, n_hc, reps = 40, 40, 300
    idx = list(range(n_pd))
    def ratio(pd_c, hc_c, key):
        f = tf.mean_abs_change_per_year(hc_c, range(len(hc_c)), key, max_gap=1.0)[0]
        return tf.mean_abs_change_per_year(pd_c, idx, key)[0] / f if f > 0 else float("inf")
    # r calibrated with a mismatched generator: PD and controls at the same level
    cal = [(fake_cohort(rng, n_pd, 0.0, 0.0), fake_cohort(rng, n_hc, 0.0, 0.0)) for _ in range(reps)]
    r_u = float(np.percentile([ratio(a, b, "u") for a, b in cal], 95))
    r_x = float(np.percentile([ratio(a, b, "values") for a, b in cal], 95))
    # reality: controls sit near zero (mostly clipped), no-progression PD sits above zero
    real = [(fake_cohort(rng, n_pd, -1.0, 0.0), fake_cohort(rng, n_hc, 1.0, 0.0)) for _ in range(reps)]
    pass_u = np.mean([ratio(a, b, "u") >= r_u for a, b in real])
    pass_x = np.mean([ratio(a, b, "values") >= r_x for a, b in real])
    k = int(round(pass_u * reps))
    lo = (lambda p, n, z=1.96: (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n))(pass_u, reps)
    assert lo <= 0.05 and pass_u <= 0.08, f"no-progression PD passed the unclipped size test {k}/{reps} times"
    assert pass_x > 0.5, f"the clipped scale did not show the zero-floor problem ({pass_x:.2f})"
    # the full signal_test: a no-progression cohort fails, a progressing one passes, few controls -> direction only
    pd0, pd1, hc = fake_cohort(rng, n_pd, -1.0, 0.0), fake_cohort(rng, n_pd, -1.0, 0.05), fake_cohort(rng, n_hc, 1.0, 0.0)
    st0, st1 = tf.signal_test(pd0, idx, hc, r=r_u), tf.signal_test(pd1, idx, hc, r=r_u)
    assert st0["scale"] == "u" and st0["ok"] is False and st1["ok"] is True and st1["size_ok"] and st1["direction_ok"], (st0, st1)
    win = quiet(pl.filter_pd_window, pd1, 1.5)
    assert all(len(q["u"]) == len(q["times"]) == 2 and np.array_equal(q["u"], p0["u"][:2]) for q, p0 in zip(win, pd1)), "window filter lost u"
    few = tf.signal_test(pd1, idx, hc[:10], r=r_u)
    assert few["size_run"] is False and few["ok"] is True, few
    assert tf.signal_test(pd1, idx, hc, r=None)["ok"] is None, "signal decided without a registered r"
    moved = [p if i in idx[:20] else dict(p, values=p["values"] * 0, u=p["u"] * 0) for i, p in enumerate(pd1)]
    assert tf.signal_test(moved, idx[:20], hc, r=r_u) == tf.signal_test(pd1, idx[:20], hc, r=r_u), "used patients outside idx"
    return (f"r calibrated on a mismatched generator: unclipped r={r_u:.3f} lets no-progression PD pass {k}/{reps} with controls "
            f"near zero; the clipped scale would let {100 * pass_x:.0f}% pass; progressing PD passes; <30 controls -> direction only")


def test_r_change():
    gt, W, L, ad, pdp = data()
    k, a = gt["AD"]["k"], gt["AD"]["a"]
    pts = simulate(L, gt, k, a, [1.0] * 12, [0.0, 1.0, 2.0, 3.0], 0.0, 5)
    s = tf.summarize(tf.per_patient(tf.evaluate(pts, L, k, a), len(pts)))
    assert s["r_change"] > 0.9999, f"noise-free r {s['r_change']}"
    zero = {key: np.ones(12) if key in ("n", "nr", "hp") else np.zeros(12) for key in tf.STATS}
    zero["so"], zero["soo"] = np.arange(12.0), np.arange(12.0) ** 2 + 1
    assert tf.summarize(zero)["r_change"] is None, "zero predicted change must give r n/a"
    small = tf.summarize(tf.per_patient(tf.evaluate(pts[:9], L, k, a), 9))
    assert small.get("suppressed"), "9 patients not suppressed"
    return f"noise-free r={s['r_change']:.6f}; zero-change prediction gives n/a; 9-patient cell suppressed"


def test_split_fractions():
    for n in (7, 33, 100, 544):
        old = np.random.RandomState(pl.SEED).permutation(n)
        tr, va, te = pl.patient_split(n)
        assert (tr == old[:int(0.70 * n)]).all() and (va == old[int(0.70 * n):int(0.70 * n) + int(0.15 * n)]).all(), "default split changed"
    tr, va, te = pl.patient_split(100, fractions=(0.4, 0.2))
    assert (len(tr), len(va), len(te)) == (40, 20, 40), (len(tr), len(va), len(te))
    assert sorted(np.concatenate([tr, va, te])) == list(range(100)), "split is not a partition"
    return "default 70/15/15 unchanged for 4 sizes; (0.4, 0.2) gives 40/20/40; partition holds"


def test_check_paste():
    assert scan("loaded 12 patients\nfit k=0.0366") == [], "clean text flagged"
    planted = {"PPMI3001": 1, "OAS30001": 2, "002_S_0295": 3, "AD_042": 4, "PD_007": 5}
    for pid in planted:
        assert scan(f"line one\nsubject {pid} here"), f"{pid} not caught"
    import check_paste
    fake = check_paste.self_test()
    r = subprocess.run([sys.executable, "check_paste.py"], cwd=HERE, input="x\nPPMI3001\n", capture_output=True, text=True)
    assert r.returncode == 1 and "PPMI3001" not in r.stdout + r.stderr, "scrubber echoed the id or passed it"
    r = subprocess.run([sys.executable, "check_paste.py"], cwd=HERE, input="free text\n  PD patients with 3+ scans: 2\n",
                       capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.splitlines()[:2] == ["[line withheld]", "  PD patients with 3+ scans: <10"], r.stdout
    # the paste-back lines of the real prep format pass, from prep_ppmi.py's synthetic self-test output
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE", PYTHONIOENCODING="utf-8")
    prep = subprocess.run([sys.executable, "prep_ppmi.py", "--self-test"], cwd=HERE, capture_output=True, env=env)
    out, _, _, _ = check_paste.filter_text(prep.stdout.decode("utf-8"))
    for want in ("[DIAGNOSTICS] after dropping incomplete rows", "  PD patients with 2+ scans:", "  PD patients with 3+ scans:",
                 "  Region-timepoints at burden x = 0", "  Region-pairs at x = 0 in both", "  Subject funnel:",
                 "    5. Patients with 2+ PD scans in the saved file:", "controls with 2+ scans",
                 "  Control subjects with 2+ scans and complete w-scores:"):
        assert any(s.startswith(want) or want in s for s in out if s != check_paste.WITHHELD), f"paste-back line withheld: {want}"
    return f"{len(ID_PATTERNS)} id patterns; {fake}; ids not echoed; counts under 10 masked; prep paste-back lines pass"


def test_self_tests():
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE")
    out = []
    for script in ("transfer.py", "prep_ppmi.py", "calibrate.py"):
        r = subprocess.run([sys.executable, script, "--self-test"], cwd=HERE, capture_output=True, text=True, env=env)
        assert r.returncode == 0, f"{script} --self-test failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
        out.append(script)
    return "passed: " + ", ".join(out)


def test_train_checks():
    import pandas as pd
    gt, W, L, ad, pdp = data()
    args = Namespace(ad_source="synthetic", pd_source="synthetic", pd_max_years=None)
    tr40 = set(pl.patient_split(len(pdp), fractions=tf.TRAIN_CHECK_FRACTIONS)[0])
    rng = np.random.RandomState(3)
    moved = [p if i in tr40 else dict(p, values=rng.uniform(0, 1, p["values"].shape), times=p["times"] * 1.7) for i, p in enumerate(pdp)]
    old = tf.load_cohorts
    outs = []
    try:
        for cohort in (pdp, moved):
            tf.load_cohorts = lambda *a, c=cohort, **kw: (gt, W, L, ad, c)
            buf = StringIO()
            with redirect_stdout(buf):
                assert tf.train_checks(args) == 0
            outs.append(buf.getvalue())
    finally:
        tf.load_cohorts = old
    assert outs[0] == outs[1], "train checks changed when patients outside the 40% train set changed"
    text = outs[0]
    for word in ("Huber", "improvement", "persistence", "clock", "refit"):
        assert word not in text, f"performance text in train checks: {word}"
    assert not scan(text) and not any(str(p["patient_id"]) in text for p in ad + pdp), "id-like text in train checks"
    out = json.loads(text.split("[TRAIN CHECKS JSON]")[1])
    sel = np.concatenate([pdp[i]["values"] for i in sorted(tr40)])
    assert abs(out["pd_train40"]["zero_share"] - (sel == 0).mean()) < 1e-12 and out["pd_train40"]["n_patients"] == len(tr40)
    assert tf.coarse([1] * 20 + [2] * 3, 1) == {"values": [1.0], "probs": [1.0]}, "a small bin was printed"
    with tempfile.TemporaryDirectory() as tmp:
        rows = []
        for j in range(40):
            base = rng.normal(0, 1, 82)
            for t in (0.0, 1.0, 2.0):
                rows.append(dict({"patient_id": f"HCT_{j}", "time_years": t}, **dict(zip(gt["region_order"], base + rng.normal(0, 0.06, 82)))))
        hc = Path(tmp) / tf.HC_PPMI_NAME
        pd.DataFrame(rows).to_csv(hc, index=False)
        buf = StringIO()
        with redirect_stdout(buf):
            tf.train_checks(args, hc_path=hc)
        h = json.loads(buf.getvalue().split("[TRAIN CHECKS JSON]")[1])["hc_noise"]["all_gaps"]
    assert abs(h["sigma_w_mad"] - 0.06) < 0.006 and abs(h["sigma_x_mad"] - 0.02) < 0.002, h
    return (f"identical when every patient outside the 40% set changes; no performance or id text; zero share matches; "
            f"small bins merged; planted control noise 0.06 recovered as {h['sigma_w_mad']:.4f} (sigma_x {h['sigma_x_mad']:.4f})")


CAL_REPORT = pl.BASE_DIR / "results" / "calibration_placeholder" / "calibration_report.json"
CONTROL_RATE = 0.99


def calibrated(key):
    """The provisional calibration report and, for its chosen statistic and margin at the binding level,
    the set-B rate of `key` ("differs_B" or "power_B"); (None, None) when there is no report."""
    if not CAL_REPORT.exists():
        return None, None
    rep = json.loads(CAL_REPORT.read_text())
    if rep["chosen"] is None:
        return rep, None
    return rep, rep["levels"][rep["binding_level"]]["pick_rates"][key]["rate"]


def control_check(summ, rep, rate, want):
    """Assert `want` when the calibration gives it at least CONTROL_RATE of the time in the matching cell."""
    if rep is None:
        assert summ["verdict"] == tf.NOT_REGISTERED, summ["verdict"]
        return f"verdict {summ['verdict']!r} (no calibration report at {CAL_REPORT.parent.name})"
    ch = rep["chosen"]
    if ch is None:
        assert summ["verdict"] == tf.NOT_REGISTERED, summ["verdict"]
        return f"verdict {summ['verdict']!r} (calibration chose no margin)"
    tag = f"{ch['statistic']} at {ch['margin']} ({rep['status']} calibration, calibrated rate {100 * rate:.1f}%)"
    if rate >= CONTROL_RATE:
        assert summ["verdict"] == want, f"verdict {summ['verdict']!r}, expected {want!r} with {tag}"
        return f"verdict {want!r} with {tag}"
    return f"NOT ASSERTED: calibrated rate below {100 * CONTROL_RATE:.0f}%; verdict {summ['verdict']!r} with {tag}"


def test_transfer_end_to_end_ids():
    """Also W1a: the fixture's PD follows a different rule (a/k x2.29), so with a calibration report the
    verdict must be "useful but rule differs" when the calibration gives that at least 99% of the time."""
    gt, W, L, ad, pdp = data()
    ids = [str(p["patient_id"]) for p in ad + pdp]
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE")
    rep, rate = calibrated("differs_B")
    with tempfile.TemporaryDirectory() as tmp:
        base = [sys.executable, "pipeline.py", "--mode", "transfer", "--ad-source", "synthetic", "--pd-source", "synthetic",
                "--n-null", "1", "--n-refit", "2", "--results-dir", tmp] + (["--calibration", str(CAL_REPORT)] if rep else [])
        r0 = subprocess.run(base, cwd=HERE, capture_output=True, text=True, env=env)
        assert r0.returncode == 1 and "missing" in r0.stdout, "transfer ran without prereg.json"
        r1 = subprocess.run(base + ["--write-prereg"], cwd=HERE, capture_output=True, text=True, env=env)
        assert r1.returncode == 0, r1.stdout[-2000:] + r1.stderr[-2000:]
        r2 = subprocess.run(base, cwd=HERE, capture_output=True, text=True, env=env)
        assert r2.returncode == 0, r2.stdout[-3000:] + r2.stderr[-3000:]
        texts = {"stdout": r0.stdout + r1.stdout + r2.stdout + r2.stderr}
        for f in Path(tmp).iterdir():
            texts[f.name] = f.read_text()
        assert {"prereg.json", "summary.json", "summary.md"} <= set(texts), f"missing outputs: {sorted(texts)}"
        hits = [(name, pat) for name, t in texts.items() for pat in ID_PATTERNS if re.search(pat, t)]
        hits += [(name, "loaded id") for name, t in texts.items() if any(i in t for i in ids)]
        assert not hits, f"id-like strings found in: {sorted(set(n for n, _ in hits))}"
        summ = json.loads(texts["summary.json"])
        Path(HERE.parent / "baseline" / "e2e_transfer_stdout.txt").write_text(r2.stdout)
        Path(HERE.parent / "baseline" / "e2e_summary.md").write_text(texts["summary.md"])
    ctl = control_check(summ, rep, rate, "useful but rule differs")
    return f"refused without prereg; ran after; primary={summ['primary_label']}; no id in stdout or {len(texts) - 1} result files; {ctl}"


def test_same_rule_control():
    """W1b: PD built with the AD rule itself, the calibration's strong 'same' cell (true k, a from the
    params file, c of the binding level, the params' PD block, PD seeds, 100 patients), AD from the
    fixture, then the full registered transfer run in process. The cohort seed below was fixed before
    this control was first run and is not changed after seeing a result."""
    import calibrate as cb
    rep, rate = calibrated("power_B")
    if rep is None or rep["chosen"] is None:
        return "SKIPPED: no calibration report with a chosen margin"
    P = json.loads((HERE / "calibration_params.json").read_text())
    gt, W, L, ad, _ = data()
    seed_idx = [gt["region_order"].index(r) for r in gt["PD"]["seeds"]]
    c = rep["levels"][rep["binding_level"]]["level"]["c"]
    pdp = cb.simulate_cohort(np.random.RandomState(cb.seed_of(P["seed"], "control", "same-rule")), L, P["pd"], P["true_rule"], c,
                             seed_idx, P["pd"]["n_patients"])
    old = tf.load_cohorts
    tf.load_cohorts = lambda *a, **kw: (gt, W, L, ad, pdp)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            args = lambda w: Namespace(ad_source="synthetic", pd_source="synthetic", n_null=1, n_refit=2, write_prereg=w,
                                       pd_max_years=None, results_dir=tmp, calibration=str(CAL_REPORT))
            assert quiet(tf.run, args(True)) == 0, "rule file not written"
            assert quiet(tf.run, args(False)) in (0, None), "transfer run failed"
            summ = json.loads((Path(tmp) / "summary.json").read_text())
    finally:
        tf.load_cohorts = old
    s = summ["shared"]
    ctl = control_check(summ, rep, rate, "shared rule supported")
    return (f"same rule planted (k {P['true_rule']['k']}, a {P['true_rule']['a']}, c {c:.3f}); gate {summ['gate_label']}; "
            f"G {s['G']:+.4f} [{s['G_ci'][0]:+.4f}, {s['G_ci'][1]:+.4f}]; {ctl}")


def test_real_ad_margin_wiring():
    gt, W, L, ad, pdp = data()
    raw = [{"patient_id": p["patient_id"], "times": p["times"], "values": -p["values"] * pl.Z_CAP} for p in ad]
    buf = StringIO()
    with redirect_stdout(buf):
        res = pl.real_ad_pipeline(raw, None, L, "synthetic stand-in AD")
    g = res["margin_gate"]
    assert g is not None and g["required_margin"] == pl.PD_MARGIN_FRAC and isinstance(g["passed"], bool)
    assert "PERSISTENCE MARGIN GATE" in buf.getvalue()
    assert abs(g["model_huber"] - res["fkpp_after"][0]) < 1e-15
    return f"report-only gate wired: FKPP t>0 improvement {100 * g['relative_improvement']:+.2f}% -> passed={g['passed']}"


NOISE_SUM = re.compile(r"^(  state \d+: sum=)([-+0-9.eE]+)(, max\|corr_i\|=[0-9.]+ \[(?:PASS|FAIL)\])$")


def zero_noise(line):
    """The neural-correction conservation check prints a sum that is exactly 0 in exact arithmetic;
    its last bits depend on summation order. A sum below 1e-12 in size is compared as 0. Every other
    character of the line, and every other line, must match exactly."""
    m = NOISE_SUM.match(line)
    if m and abs(float(m.group(2))) < 1e-12:
        return m.group(1) + "0" + m.group(3)
    return line


def test_tie_break():
    import calibrate as cb
    row = lambda st, m, pw, mild, ex: {"statistic": st, "margin": m, "power_A": {"rate": pw},
                                       "differs_mild_A": {"rate": mild}, "differs_A": {"rate": ex}}
    full_tie = [row("E", 0.95, 1.0, 0.76, 1.0), row("G", 0.03, 1.0, 0.76, 1.0), row("G", 0.02, 1.0, 0.76, 1.0)]
    for rows in (full_tie, full_tie[::-1]):
        pick, tied = cb.pick_pair(rows)
        assert (pick["statistic"], pick["margin"]) == ("G", 0.02) and len(tied) == 3, "full tie: G, then the smaller margin"
    pick, tied = cb.pick_pair([row("G", 0.02, 1.0, 0.70, 1.0), row("E", 0.95, 1.0, 0.78, 1.0)])
    assert pick["statistic"] == "E" and len(tied) == 1, "E detects x1.5 more, so E wins"
    pick, _ = cb.pick_pair([row("G", 0.02, 0.90, 0.95, 1.0), row("E", 0.90, 1.0, 0.50, 1.0)])
    assert pick["statistic"] == "E", "power decides first"
    pick, _ = cb.pick_pair([row("G", 0.02, 1.0, 0.80, 0.90), row("E", 0.90, 1.0, 0.80, 1.0)])
    assert pick["statistic"] == "E", "x2.29 detection decides after x1.5"
    assert cb.pick_pair([]) == (None, [])
    return "full tie -> G 0.02 (either input order); E with higher x1.5 detection -> E; power, then x1.5, then x2.29 decide first"


def test_default_run_identical():
    if not (BASELINE / "synthetic_baseline.txt").exists():
        return "SKIPPED: synthetic_baseline.txt not found, default run not compared"
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE", PYTHONHASHSEED="0")
    r = subprocess.run([sys.executable, "-u", "pipeline.py"], cwd=HERE, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    old = (BASELINE / "synthetic_baseline.txt").read_text().splitlines()
    new = (r.stdout + r.stderr).splitlines()
    diff = [(i + 1, a, b) for i, (a, b) in enumerate(zip(old, new)) if zero_noise(a) != zero_noise(b)]
    assert len(old) == len(new) and not diff, (
        f"{len(diff)} differing lines; lengths {len(old)} vs {len(new)}\n"
        + "\n".join(f"  L{n}:\n    baseline: {a}\n    new     : {b}" for n, a, b in diff))
    n_noise = sum(1 for a, b in zip(old, new) if a != b)
    return (f"default synthetic run identical to baseline ({len(old)} lines; {n_noise} neural-correction "
            f"conservation sums below 1e-12 compared as 0)")


TESTS = [test_classify, test_tie_break, test_gate, test_r_change, test_split_fractions, test_check_paste, test_shared_stats, test_verdict, test_registration_requirements,
         test_rule_file_tracking, test_train_checks, test_hc_source, test_signal_test, test_patient_clock_restart, test_prep_manifests, test_self_tests, test_c_recovery, test_c_identity,
         test_null_worse, test_transfer_end_to_end_ids, test_same_rule_control, test_real_ad_margin_wiring, test_default_run_identical]

if __name__ == "__main__":
    pick = sys.argv[1:]
    failed = 0
    for t in TESTS:
        if pick and t.__name__ not in pick:
            continue
        t0 = time.time()
        try:
            msg = t()
            print(f"{'SKIPPED' if msg.startswith('SKIPPED') else 'PASS'} {t.__name__} ({time.time() - t0:.0f}s): {msg}", flush=True)
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__} ({time.time() - t0:.0f}s): {e}", flush=True)
    sys.exit(1 if failed else 0)
