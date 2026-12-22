"""Comparisons on the 32 real populations: ordering of pairs, intervals for one population and for the ratio of two,
errors and coverage by source group. The 90% intervals of a source group are calibrated on the other nine; confidence
intervals come from a bootstrap over the source groups. Output: results/comparisons.json with the entries
  ordering|quantity|sizes|factor     pairs ordered correctly (%) at equal or different sample sizes, by the factor between the population values
  common|quantity|factor             the plug-in estimate after reducing the larger sample to the size of the smaller one
  pair_interval, calls               intervals for the ratio of two populations and the pairs called different from them
  interval, conservative             width, interval score and coverage of the intervals for one population
  combination, sources, coverage_ci, ratio    untrained combinations of classical estimates, source groups, ratio to the strongest classical estimator
"""

import numpy as np

import specpfn_lib as S
from evaluation import BANDS, CLASSICAL, METHODS, SIZES, SP, bootstrap_counts, by_sample, load, rmse, save, source_group
from specpfn_model import quantile

C = load("real")
C["src"] = [source_group(q) for q in C["pop"]]
srcs, rng, OUT = sorted(C.src.unique()), np.random.default_rng(16), {}
percentiles = lambda v: np.percentile(v, [2.5, 97.5], axis=0)


def interval_score(width, excess):
    """width plus 20 times the distance between the population value and a 90% interval that does not contain it."""
    return width + 20 * np.maximum(excess, 0)


def ordering(fn, d, A, T, pairs, mode, size_pairs):
    i, j, a, b, dt, sg = pairs
    ok = {
        m: np.mean([np.sign(A[m][i, u] - A[m][j, v]) == sg[:, None] for u, v in size_pairs], 0).mean(1) for m in METHODS
    }
    test = np.isin(T.index, d.loc[d.set == "test", "pop"])
    for lo, hi, name in BANDS:
        k = (
            (np.abs(dt) >= lo) & (np.abs(dt) <= hi)
            if name in ("1.05-1.22", "all")
            else (np.abs(dt) > lo) & (np.abs(dt) <= hi)
        )
        r = dict(pairs=int(k.sum()), acc={m: 100 * float(ok[m][k].mean()) for m in METHODS})
        if name == "1.05-1.22":
            c = bootstrap_counts(rng, len(srcs))
            w = np.where(a == b, c[:, a], c[:, a] * c[:, b])[:, k]
            w = w[w.sum(1) > 0]
            B = np.stack([100 * (w @ ok[m][k]) / w.sum(1) for m in METHODS], 1)
            r["ci"] = {m: percentiles(B[:, q]).tolist() for q, m in enumerate(METHODS)}
            r["gain_ci"] = {m: percentiles(B[:, 0] - B[:, q]).tolist() for q, m in enumerate(METHODS) if q}
            t = k & test[i] & test[j]
            r["test_only"] = dict(pairs=int(t.sum()), acc={m: 100 * float(ok[m][t].mean()) for m in METHODS})
            if mode == "equal":
                r["by_n"] = {
                    n: {
                        m: 100 * float(np.mean(np.sign(A[m][i[k], u] - A[m][j[k], u]) == sg[k][:, None]))
                        for m in METHODS
                    }
                    for u, n in enumerate(SIZES)
                }
        OUT[f"ordering|{fn}|{mode}|{name}"] = r
    if mode == "different":
        P = A["Plug-in"]
        ok = np.mean([np.sign(P[i, min(u, v)] - P[j, min(u, v)]) == sg[:, None] for u, v in size_pairs], 0).mean(1)
        for lo, hi, name in BANDS:
            OUT[f"common|{fn}|{name}"] = 100 * float(ok[(np.abs(dt) >= lo) & (np.abs(dt) <= hi)].mean())


def ratio_intervals(fn, A, pairs, mode, size_pairs):
    i, j, a, b, dt, sg = pairs
    g = np.stack([A[SP][i, u] - A[SP][j, v] for u, v in size_pairs], 1)  # pair x sizes x sample
    h = np.stack([np.sqrt(A["hw0.9"][i, u] ** 2 + A["hw0.9"][j, v] ** 2) for u, v in size_pairs], 1)
    score, q = np.abs(g - dt[:, None, None]) / h, np.zeros(len(i))
    for s, t in {(s, t) for s, t in zip(a, b)}:  # calibrated without the two source groups
        q[(a == s) & (b == t)] = quantile(score[~np.isin(a, (s, t)) & ~np.isin(b, (s, t))].ravel(), 0.9)
    q = q[:, None, None]
    inside, called, right = score <= q, np.abs(g) > q * h, np.sign(g) == sg[:, None, None]
    OUT[f"pair_interval|{fn}|{mode}"] = dict(coverage=100 * float(inside.mean()), width=float(np.median(2 * q * h)))
    for lo, hi, name in [(1e-9, 0.05, "<1.05")] + BANDS:
        k = (np.abs(dt) >= lo) & (np.abs(dt) <= hi)
        OUT[f"calls|{fn}|{mode}|{name}"] = dict(
            pairs=int(k.sum()),
            called=100 * float(called[k].mean()),
            correct=100 * float(right[k][called[k]].mean()),
            coverage=100 * float(inside[k].mean()),
        )


def single_intervals(fn, d):
    """intervals around every estimator; Spec-PFN with the widths of the scale model and with a constant width."""

    def add(key, estimator, half_width):
        width, score, inside = [], [], []
        for s in srcs:
            other = d.src != s
            e = (d[estimator] - d.truth).abs()
            h = half_width(e, other)
            width.append(2 * h)
            inside.append(e[~other].values <= h)
            score.append(interval_score(2 * h, e[~other].values - h))
        width, score, inside = (np.concatenate(v) for v in (width, score, inside))
        OUT[f"interval|{fn}|{key}"] = dict(
            width=float(np.median(width)), score=float(score.mean()), coverage=100 * float(inside.mean())
        )

    constant = lambda e, other: np.full((~other).sum(), quantile(e[other], 0.9))
    add(SP, SP, lambda e, other: d["hw"][~other].values)
    for m in CLASSICAL:
        add(m, m, constant)
    add("constant", SP, constant)
    # the largest quantile of the nine calibration sources in place of the quantile of all their samples
    score = (d[SP] - d.truth).abs() / d["hw0.9"]
    q = {s: quantile(score[d.src == s], 0.9) for s in srcs}
    h = d["hw0.9"] * d.src.map({s: max(v for t, v in q.items() if t != s) for s in srcs})
    inside = (d[SP] - d.truth).abs() <= h
    OUT[f"conservative|{fn}"] = dict(
        sources=(100 * inside.groupby(d.src).mean()).to_dict(),
        coverage=100 * float(inside.mean()),
        width=float(np.median(2 * h)),
    )


def sources_and_ratio(fn, d):
    combined = {
        "median of three": d[["Kong-Valiant", "Reciprocal extrapolation", "Simulation-based inversion"]].median(axis=1),
        "mean of two": d[["Kong-Valiant", "Reciprocal extrapolation"]].mean(axis=1),
    }
    OUT[f"combination|{fn}"] = {
        k: [rmse((v - d.truth)[m]) for m in (d.n > 0, d.set == "dev", d.set == "test")] for k, v in combined.items()
    }
    inside = (d.truth - d[SP]).abs() <= d.hw
    OUT[f"sources|{fn}"] = {
        s: dict(
            pops=int(x["pop"].nunique()),
            samples=len(x),
            coverage=100 * float(inside[x.index].mean()),
            rmse={m: rmse(x[m] - x.truth) for m in METHODS},
        )
        for s, x in d.groupby("src")
    }
    k, size = inside.groupby(d.src).sum().values, d.groupby("src").size().values
    w = bootstrap_counts(rng, len(srcs))
    OUT[f"coverage_ci|{fn}"] = percentiles(100 * (w @ k) / (w @ size)).tolist()
    # RMSE relative to the strongest classical estimator, which is either fixed or chosen anew in every resample
    for part in ("all", "dev", "test"):
        x = d if part == "all" else d[d.set == part]
        SE = np.stack([((x[m] - x.truth) ** 2).groupby(x.src).sum().values for m in METHODS], 1)
        size = x.groupby("src").size().values
        full = np.sqrt(SE.sum(0) / size.sum())
        best, w = 1 + int(np.argmin(full[1:])), bootstrap_counts(rng, len(size))
        s = np.sqrt((w @ SE) / (w @ size)[:, None])
        OUT[f"ratio|{fn}|{part}"] = dict(
            best=METHODS[best],
            ratio=float(full[0] / full[best]),
            ci_reselected=percentiles(s[:, 0] / s[:, 1:].min(1)).tolist(),
            ci_fixed=percentiles(s[:, 0] / s[:, best]).tolist(),
        )


for fn in S.FUN:
    d = C[C.functional == fn].copy()
    d["hw"] = 0.0  # half-widths calibrated on the other source groups
    for s in srcs:
        k = d.src == s
        d.loc[k, "hw"] = d.loc[k, "hw0.9"] * quantile(((d.truth - d[SP]).abs() / d["hw0.9"])[~k], 0.9)
    T = d.groupby("pop").truth.first()
    A = {m: by_sample(d, m, T.index) for m in METHODS + ["hw0.9"]}
    group = np.array([srcs.index(source_group(q)) for q in T.index])
    i, j = np.triu_indices(len(T), 1)
    dt = T.values[i] - T.values[j]
    pairs = (i, j, group[i], group[j], dt, np.sign(dt))
    for mode in ("equal", "different"):
        size_pairs = [(u, v) for u in range(4) for v in range(4) if (u == v) == (mode == "equal")]
        ordering(fn, d, A, T, pairs, mode, size_pairs)
        ratio_intervals(fn, A, pairs, mode, size_pairs)
    single_intervals(fn, d)
    sources_and_ratio(fn, d)
    o = {mode: OUT[f"ordering|{fn}|{mode}|1.05-1.22"]["acc"] for mode in ("equal", "different")}
    print(
        fn,
        "closely matched pairs ordered correctly (%)",
        {mode: {m: round(v[m], 1) for m in (SP, "Plug-in")} for mode, v in o.items()},
        "coverage of the intervals for a ratio",
        {mode: round(OUT[f"pair_interval|{fn}|{mode}"]["coverage"], 1) for mode in o},
    )
save("comparisons", OUT)
