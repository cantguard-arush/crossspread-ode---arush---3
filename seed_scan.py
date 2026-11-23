import argparse
import csv
import sys
import numpy as np

n_regions = 82
n_times = 200
gap_min = 1e-6
std_min = 1e-8
null_seed = 42
focus = ("entorhinal", "hippocampus")


def norm_laplacian(w):
    s = w.sum(axis=1)
    if not (s > 0).all():
        raise ValueError("connectome has an isolated node")
    di = 1.0 / np.sqrt(s)
    return np.eye(len(w)) - di[:, None] * w * di[None, :]


def make_pairs(order):
    order = list(order)
    if len(order) != n_regions:
        raise ValueError(f"expected {n_regions} regions, got {len(order)}")
    index = {name: i for i, name in enumerate(order)}
    pairs = []
    for name in order:
        if name.startswith("L_"):
            right = "R_" + name[2:]
            if right not in index:
                raise ValueError("a left region has no right partner")
            pairs.append((name[2:], index[name], index[right]))
    if len(pairs) != 41:
        raise ValueError(f"expected 41 bilateral pairs, got {len(pairs)}")
    return pairs


def check_pattern(pattern):
    p = np.asarray(pattern, dtype=np.float64)
    if p.shape != (n_regions,):
        raise ValueError(f"pattern must have length {n_regions}")
    if not np.isfinite(p).all():
        raise ValueError("pattern has a non-finite value")
    if p.std() < std_min:
        raise ValueError("pattern is constant")
    return p


def spectrum(lap):
    vals, vecs = np.linalg.eigh(lap)
    if not np.isfinite(vals).all():
        raise ValueError("laplacian has a non-finite eigenvalue")
    if vals[1] < gap_min:
        raise ValueError("connectome has no spectral gap")
    return vals, vecs


def curves(vals, vecs, pairs, pattern):
    top = 4.0 / vals[1]
    times = top * np.arange(1, n_times + 1) / n_times
    x0 = np.zeros((len(vals), len(pairs)))
    for k, (_, a, b) in enumerate(pairs):
        x0[a, k] = 1.0
        x0[b, k] = 1.0
    coef = vecs.T @ x0
    decay = np.exp(-times[:, None] * vals[None, :])
    x = np.einsum("ik,tk,kp->tip", vecs, decay, coef, optimize=True)
    xc = x - x.mean(axis=1, keepdims=True)
    pc = pattern - pattern.mean()
    num = np.einsum("tip,i->tp", xc, pc)
    den = np.sqrt((xc ** 2).sum(axis=1)) * np.sqrt((pc ** 2).sum())
    ok = den > 1e-12
    r = np.where(ok, num / np.where(ok, den, 1.0), 0.0)
    return times, r, x


def scan_pairs(lap, pattern, pairs):
    pattern = check_pattern(pattern)
    vals, vecs = spectrum(lap)
    _, r, _ = curves(vals, vecs, pairs, pattern)
    peak = r.argmax(axis=0)
    rows = []
    for k, (name, _, _) in enumerate(pairs):
        rows.append({
            "pair": name,
            "r_peak": float(r[peak[k], k]),
            "t_frac": float((peak[k] + 1) / n_times),
            "r_first": float(r[0, k]),
            "r_end": float(r[-1, k]),
            "pinned": bool(peak[k] in (0, n_times - 1)),
        })
    rows.sort(key=lambda d: -d["r_peak"])
    for i, row in enumerate(rows):
        row["rank"] = i + 1
    return rows


def rewired_p(w, pattern, pairs, n, null_fn, observed, seed=null_seed):
    rng = np.random.RandomState(seed)
    best = []
    skipped = 0
    for _ in range(n):
        w2 = null_fn(w, rng)
        try:
            rows = scan_pairs(norm_laplacian(w2), pattern, pairs)
        except ValueError:
            skipped += 1
            continue
        best.append(rows[0]["r_peak"])
    best = np.array(best)
    p = (1 + int((best >= observed).sum())) / (1 + len(best))
    return p, best, skipped


def show(rows, p, n_null, skipped):
    print(f"\n{'rank':>4} {'pair':<24} {'r_peak':>7} {'t_frac':>7} {'r_first':>8} {'r_end':>7} pinned")
    for row in rows[:10]:
        print(f"{row['rank']:>4} {row['pair']:<24} {row['r_peak']:>7.3f} {row['t_frac']:>7.3f} "
              f"{row['r_first']:>8.3f} {row['r_end']:>7.3f} {row['pinned']}")
    print("")
    for name in focus:
        row = next(r for r in rows if r["pair"] == name)
        print(f"{name}: rank {row['rank']}, r_peak {row['r_peak']:.3f}, t_frac {row['t_frac']:.3f}, pinned {row['pinned']}")
    print(f"\nrewired null: n={n_null}, skipped (no spectral gap)={skipped}, p={p:.4f}")
    print("a low p means the pattern follows the connectome, not that the top pair is the true seed")


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "pair", "r_peak", "t_frac", "r_first", "r_end", "pinned"])
        for row in rows:
            w.writerow([row["rank"], row["pair"], f"{row['r_peak']:.6f}", f"{row['t_frac']:.6f}",
                        f"{row['r_first']:.6f}", f"{row['r_end']:.6f}", row["pinned"]])


def run_cohort(cohort, which, n_rewire, out):
    import pipeline as pl
    import transfer as tf
    gt, w, lap, ad, _, _, _ = pl.load_and_validate(cohort)
    if cohort != "synthetic":
        ad, _ = pl.atrophy_score_normalize_patients(ad, f"{cohort} AD")
    pick = np.argmin if which == "first" else np.argmax
    pattern = np.mean([p["values"][pick(p["times"])] for p in ad], axis=0)
    pairs = make_pairs(gt["region_order"])
    rows = scan_pairs(lap, pattern, pairs)

    def null_fn(ww, rng):
        return tf.shuffle_connectome(ww, rng)[0]

    p, best, skipped = rewired_p(w, pattern, pairs, n_rewire, null_fn, rows[0]["r_peak"])
    print(f"\n[SEED SCAN] cohort={cohort} pattern={which} scan, {len(ad)} patients, group mean over patients")
    show(rows, p, len(best), skipped)
    if out:
        write_csv(rows, out)
        print(f"wrote {out}")
    return 0


def random_conn(rng):
    n = n_regions
    a = np.triu(rng.rand(n, n) < 0.08, 1)
    w = np.triu(a * rng.uniform(0.2, 1.0, (n, n)), 1)
    w = w + w.T
    for i in range(n):
        j = (i + 1) % n
        w[i, j] = w[j, i] = max(w[i, j], 0.5)
    return w


def hub_conn(rng, pairs):
    n = n_regions
    s = rng.lognormal(0.0, 1.0, n)
    pos = rng.rand(n, 3)
    d = np.sqrt(((pos[:, None, :] - pos[None, :, :]) ** 2).sum(axis=2))
    w = np.sqrt(np.outer(s, s)) * np.exp(-d / 0.3)
    np.fill_diagonal(w, 0.0)
    for _, a, b in pairs:
        w[a, b] *= 10.0
        w[b, a] = w[a, b]
    return w


def planted(lap, pairs, name, frac, noise, rng):
    vals, vecs = spectrum(lap)
    k = [p[0] for p in pairs].index(name)
    x0 = np.zeros(n_regions)
    x0[pairs[k][1]] = 1.0
    x0[pairs[k][2]] = 1.0
    t = frac * 4.0 / vals[1]
    x = vecs @ (np.exp(-t * vals) * (vecs.T @ x0))
    x = x / x.max()
    return x + noise * rng.normal(size=n_regions)


def edge_swap(w, rng, per_edge=10):
    w = w.copy()
    edges = [tuple(e) for e in np.argwhere(np.triu(w > 0, 1))]
    ne = len(edges)
    for _ in range(per_edge * ne):
        i, j = rng.randint(ne, size=2)
        a, b = edges[i]
        c, d = edges[j]
        if rng.rand() < 0.5:
            c, d = d, c
        if len({a, b, c, d}) < 4 or w[a, d] > 0 or w[c, b] > 0:
            continue
        wab, wcd = w[a, b], w[c, d]
        w[a, b] = w[b, a] = w[c, d] = w[d, c] = 0.0
        w[a, d] = w[d, a] = wab
        w[c, b] = w[b, c] = wcd
        edges[i] = (a, d)
        edges[j] = (c, b)
    return w


def rank_of(rows, name):
    return next(r["rank"] for r in rows if r["pair"] == name)


def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def self_test():
    from scipy.linalg import expm
    from prep_oasis import REGION_ORDER
    print("# SEED SCAN SELF-TEST -- synthetic only, no file is read")
    pairs = make_pairs(REGION_ORDER)
    planted_names = ("entorhinal", "hippocampus", "putamen")

    w = random_conn(np.random.RandomState(1))
    lap = norm_laplacian(w)
    vals, vecs = spectrum(lap)
    rng = np.random.RandomState(2)
    pat = rng.normal(size=n_regions)
    times, _, x = curves(vals, vecs, pairs, pat)
    worst = 0.0
    for k in (0, 7, 20, 40):
        x0 = np.zeros(n_regions)
        x0[pairs[k][1]] = 1.0
        x0[pairs[k][2]] = 1.0
        for ti in (0, 49, 120, 199):
            ref = expm(-times[ti] * lap) @ x0
            worst = max(worst, float(np.abs(ref - x[ti, :, k]).max()))
    assert worst < 1e-9, f"eigendecomposition differs from expm by {worst:.2e}"
    print(f"[1] PASS eigendecomposition matches scipy expm, max abs diff {worst:.1e}")

    for i, name in enumerate(planted_names):
        pat = planted(lap, pairs, name, 0.35, 0.02, np.random.RandomState(10 + i))
        rank = rank_of(scan_pairs(lap, pat, pairs), name)
        assert rank == 1, f"random connectome, planted {name} ranked {rank}"
    print("[2] PASS random connectome + ring, noise 0.02: planted entorhinal, hippocampus, putamen each rank 1")

    wh = hub_conn(np.random.RandomState(3), pairs)
    laph = norm_laplacian(wh)
    ranks = []
    for i, name in enumerate(planted_names):
        pat = planted(laph, pairs, name, 0.35, 0.05, np.random.RandomState(20 + i))
        rank = rank_of(scan_pairs(laph, pat, pairs), name)
        ranks.append(rank)
        assert rank <= 5, f"hub connectome, planted {name} ranked {rank}"
    print(f"[3] PASS hub-heavy connectome, noise 0.05: planted ranks {ranks}, all within top 5")

    pat = planted(lap, pairs, "entorhinal", 0.35, 0.15, np.random.RandomState(30))
    rank = rank_of(scan_pairs(lap, pat, pairs), "entorhinal")
    assert rank <= 3, f"random connectome, noise 0.15, entorhinal ranked {rank}"
    print(f"[4] PASS random connectome, noise 0.15: entorhinal rank {rank}")

    rows = scan_pairs(lap, w.sum(axis=1), pairs)
    n_pinned = sum(r["pinned"] for r in rows)
    assert n_pinned > 41 / 2, f"degree-only pattern pinned only {n_pinned} of 41"
    print(f"[5] PASS degree-only pattern: {n_pinned} of 41 peaks pinned")

    pat = np.random.RandomState(40).normal(size=n_regions)
    best = scan_pairs(lap, pat, pairs)[0]["r_peak"]
    assert best < 0.6, f"iid noise best r_peak {best:.3f}"
    print(f"[6] PASS iid noise: best r_peak {best:.3f}")

    good = np.random.RandomState(50).normal(size=n_regions)
    disc = np.zeros((n_regions, n_regions))
    disc[:41, :41] = w[:41, :41] + np.ones((41, 41)) - np.eye(41)
    disc[41:, 41:] = w[41:, 41:] + np.ones((41, 41)) - np.eye(41)
    bad = [
        lambda: scan_pairs(lap, good[:81], pairs),
        lambda: scan_pairs(lap, np.where(np.arange(n_regions) == 3, np.nan, good), pairs),
        lambda: scan_pairs(lap, np.where(np.arange(n_regions) == 3, np.inf, good), pairs),
        lambda: scan_pairs(lap, np.full(n_regions, 0.5), pairs),
        lambda: scan_pairs(norm_laplacian(disc), good, pairs),
    ]
    assert all(raises(f) for f in bad), "an input check did not raise"
    print("[7] PASS wrong length, nan, inf, constant pattern and no spectral gap all raise ValueError")

    n_null = 40
    other = spectrum(norm_laplacian(random_conn(np.random.RandomState(99))))[1]
    p_null = []
    for i in range(30):
        pat = other[:, :15] @ np.random.RandomState(100 + i).normal(size=15)
        obs = scan_pairs(lap, pat, pairs)[0]["r_peak"]
        p_null.append(rewired_p(w, pat, pairs, n_null, edge_swap, obs, seed=200 + i)[0])
    n_low = sum(p <= 0.05 for p in p_null)
    assert n_low <= 6, f"null smooth patterns: {n_low} of 30 have p <= 0.05"
    p_plant = []
    for i in range(10):
        pat = planted(lap, pairs, planted_names[i % 3], 0.35, 0.02, np.random.RandomState(300 + i))
        obs = scan_pairs(lap, pat, pairs)[0]["r_peak"]
        p_plant.append(rewired_p(w, pat, pairs, n_null, edge_swap, obs, seed=400 + i)[0])
    n_hit = sum(p <= 0.05 for p in p_plant)
    assert n_hit >= 9, f"planted patterns: only {n_hit} of 10 have p <= 0.05"
    p_same = []
    for i in range(10):
        pat = vecs[:, :15] @ np.random.RandomState(500 + i).normal(size=15)
        obs = scan_pairs(lap, pat, pairs)[0]["r_peak"]
        p_same.append(rewired_p(w, pat, pairs, n_null, edge_swap, obs, seed=600 + i)[0])
    print(f"[8] PASS rewired p, n={n_null} per pattern: "
          f"smooth from a different graph {n_low} of 30 have p <= 0.05 (limit 6); "
          f"planted {n_hit} of 10 have p <= 0.05 (need 9)")
    print("    positive control, smooth from the same connectome (not asserted), p: " + " ".join(f"{p:.3f}" for p in p_same))
    print("[SELF-TEST] PASSED")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--cohort", choices=["synthetic", "real", "adni", "adni-early"])
    ap.add_argument("--pattern", choices=["first", "last"], default="first")
    ap.add_argument("--n-rewire", type=int, default=100)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.self_test:
        sys.exit(self_test())
    if args.cohort is None:
        ap.error("give --self-test or --cohort")
    sys.exit(run_cohort(args.cohort, args.pattern, args.n_rewire, args.out))
