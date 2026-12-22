"""Layers of seven pretrained networks: errors, coverage, order along the depth and comparisons between layers. Spec-PFN
is trained on the extended prior, the 90% intervals are calibrated on the 32 real populations unless stated otherwise,
and confidence intervals come from a bootstrap over the networks. Output: results/layers.json
"""

import numpy as np
from scipy.stats import kendalltau

import specpfn_lib as S
from evaluation import METHODS, SIZES, SP, bootstrap_counts, by_sample, load, rmse, save
from specpfn_model import quantile

D, R, C = load("layers", extended=True), load("real", extended=True), load("real")
OTHER_USES = ["ResNet-18", "ResNet-50", "DINOv2 ViT-S/14"]  # networks that also provide other populations
BANDS = [(0.05, 0.2, "1.05-1.22"), (0.2, 0.5, "1.22-1.65"), (0.05, 99, "all")]
EXAMPLES = [("ResNet-50 layer 16", "MLP-Mixer-B/16 layer 10", 400)]
rng, OUT = np.random.default_rng(14), {}
in_band = lambda dt, lo, hi: (np.abs(dt) >= lo) & (np.abs(dt) <= hi)

for fn in S.FUN:
    d, r = D[D.functional == fn].copy(), R[R.functional == fn]
    nets, o = sorted(d.net.unique()), {}
    parts = [(k, x) for k, x in d.groupby("net")] + [("all", d)]
    o["layers"] = int(d["pop"].nunique())
    o["rmse"] = {k: {m: rmse(x[m] - x.truth) for m in METHODS + ["original models"]} for k, x in parts}
    o["rmse_by_n"] = {m: {int(n): rmse(x[m] - x.truth) for n, x in d.groupby("n")} for m in METHODS}
    # coverage, calibrated on the 32 populations and on the other layers of the same network
    score = (d.truth - d[SP]).abs() / d["hw0.9"]
    q = quantile((r.truth - r[SP]).abs() / r["hw0.9"], 0.9)
    inside = score <= q
    o["coverage"] = {k: 100 * float(inside[x.index].mean()) for k, x in parts}
    o["width"] = float((2 * q * d["hw0.9"]).median())
    own = {
        k: 100
        * float(
            np.concatenate(
                [
                    score[x.index[x["pop"] == p]] <= quantile(score[x.index[x["pop"] != p]], 0.9)
                    for p in x["pop"].unique()
                ]
            ).mean()
        )
        for k, x in parts[:-1]
    }
    o["coverage_same_network"] = dict(own, all=float(sum(own[k] * (d.net == k).mean() for k in nets)))
    # RMSE relative to the strongest classical estimator
    SE = np.array([[((x[m] - x.truth) ** 2).sum() for m in METHODS] for _, x in parts[:-1]])
    best, w = 1 + int(np.argmin(SE.sum(0)[1:])), bootstrap_counts(rng, len(nets))
    s = np.sqrt(w @ SE)
    o.update(
        strongest=METHODS[best],
        ratio=float(np.sqrt(SE.sum(0)[0] / SE.sum(0)[best])),
        ratio_ci=np.percentile(s[:, 0] / s[:, best], [2.5, 97.5]).tolist(),
    )
    x = d[~d.net.isin(OTHER_USES)]
    o["other_networks"] = dict(layers=int(x["pop"].nunique()), rmse={m: rmse(x[m] - x.truth) for m in METHODS})
    # rank agreement along the depth of each network
    o["tau"] = {m: {} for m in METHODS}
    for n in SIZES:
        for m in METHODS:
            v = []
            for _, x in d[d.n == n].groupby("net"):
                T = x.groupby("pop").truth.first()
                v += [
                    kendalltau(T.values, z.set_index("pop")[m].loc[T.index].values).statistic
                    for _, z in x.groupby("rep")
                ]
            o["tau"][m][n] = float(np.mean(v))
    # ordering of pairs of layers
    T, G = d.groupby("pop").truth.first(), d.groupby("pop").net.first()
    A = {m: by_sample(d, m, T.index) for m in METHODS + ["hw0.9"]}
    i, j = np.triu_indices(len(T), 1)
    dt, group = T.values[i] - T.values[j], np.array([nets.index(g) for g in G])
    a, b, sg = group[i], group[j], np.sign(dt)
    o["ordering"], o["common"], o["ratio_intervals"] = {}, {}, {}
    for mode in ("equal", "different"):
        size_pairs = [(u, v) for u in range(4) for v in range(4) if (u == v) == (mode == "equal")]
        ok = {
            m: np.mean([np.sign(A[m][i, u] - A[m][j, v]) == sg[:, None] for u, v in size_pairs], 0).mean(1)
            for m in METHODS
        }
        for lo, hi, name in BANDS:
            for where, k in (("any", a == a), ("between", a != b), ("within", a == b)):
                k = k & in_band(dt, lo, hi)
                e = dict(pairs=int(k.sum()), acc={m: 100 * float(ok[m][k].mean()) for m in METHODS})
                if name == "1.05-1.22" and where == "any":
                    c = np.where(a == b, w[:, a], w[:, a] * w[:, b])[:, k]
                    c = c[c.sum(1) > 0]
                    e["ci"] = {m: np.percentile(100 * (c @ ok[m][k]) / c.sum(1), [2.5, 97.5]).tolist() for m in METHODS}
                o["ordering"][f"{mode}|{name}|{where}"] = e
        # intervals for the ratio of two layers, calibrated on the pairs of the 32 populations
        TR = r.groupby("pop").truth.first()
        P, H = by_sample(r, SP, TR.index), by_sample(r, "hw0.9", TR.index)
        k, l = np.triu_indices(len(TR), 1)
        q = quantile(
            np.concatenate(
                [
                    (
                        np.abs(P[k, u] - P[l, v] - (TR.values[k] - TR.values[l])[:, None]) / np.hypot(H[k, u], H[l, v])
                    ).ravel()
                    for u, v in size_pairs
                ]
            ),
            0.9,
        )
        g = np.stack([A[SP][i, u] - A[SP][j, v] for u, v in size_pairs], 1)
        h = q * np.stack([np.hypot(A["hw0.9"][i, u], A["hw0.9"][j, v]) for u, v in size_pairs], 1)
        called, right = np.abs(g) > h, np.sign(g) == sg[:, None, None]
        o["ratio_intervals"][mode] = dict(
            coverage=100 * float((np.abs(g - dt[:, None, None]) <= h).mean()), width=float(np.median(2 * h))
        )
        for lo, hi, name in (
            (1e-9, 0.05, "<1.05"),
            (0.05, 0.2, "1.05-1.22"),
            (0.2, 0.5, "1.22-1.65"),
            (0.5, 99, ">1.65"),
        ):
            k = in_band(dt, lo, hi)
            o["ratio_intervals"][mode][name] = dict(
                pairs=int(k.sum()),
                called=100 * float(called[k].mean()),
                correct=100 * float(right[k][called[k]].mean()),
            )
    # the plug-in estimate after reducing the larger sample to the size of the smaller one
    P = A["Plug-in"]
    ok = np.mean([np.sign(P[i, min(u, v)] - P[j, min(u, v)]) == sg[:, None] for u, v in size_pairs], 0).mean(1)
    o["common"] = {name: 100 * float(ok[in_band(dt, lo, hi)].mean()) for lo, hi, name in BANDS}
    # two layers of different networks
    o["examples"] = {}
    for p1, p2, n in EXAMPLES:
        x, y = (d[(d["pop"] == p) & (d.n == n)] for p in (p1, p2))
        s = np.sign(x.truth.iloc[0] - y.truth.iloc[0])
        o["examples"][f"{p1} | {p2} | {n}"] = dict(
            truth=[float(np.exp(v.truth.iloc[0])) for v in (x, y)],
            **{
                m: [
                    float(np.exp(x[m].mean())),
                    float(np.exp(y[m].mean())),
                    100 * float(np.mean(np.sign(x[m].values[:, None] - y[m].values[None]) == s)),
                ]
                for m in (SP, "Plug-in", "Reciprocal extrapolation")
            },
        )
    c = C[C.functional == fn]
    o["real32"] = dict(extended=rmse(r[SP] - r.truth), original=rmse(c[SP] - c.truth))
    o["profile"] = {
        k: {
            p: dict(
                depth=int(z.depth.iloc[0]),
                p=int(z.p.iloc[0]),
                truth=float(z.truth.iloc[0]),
                est={m: {int(n): [float(v[m].mean()), float(v[m].std())] for n, v in z.groupby("n")} for m in METHODS},
            )
            for p, z in x.groupby("pop")
        }
        for k, x in parts[:-1]
    }
    OUT[fn] = o
    print(
        fn,
        o["layers"],
        "layers, RMSE",
        {m: round(o["rmse"]["all"][m], 3) for m in (SP, o["strongest"], "Plug-in")},
        "coverage",
        round(o["coverage"]["all"], 1),
    )
save("layers", OUT)
