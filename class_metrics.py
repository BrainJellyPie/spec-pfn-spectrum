"""Representations of single image classes: errors, coverage and ordering of the classes within each layer. Spec-PFN is
trained on the extended prior, and the 90% intervals are calibrated on the 32 real populations. Output:
results/classes.json
"""

import numpy as np

import specpfn_lib as S
from evaluation import METHODS, SIZES, SP, by_sample, load, rmse, save
from specpfn_model import quantile

D, R, OUT = load("classes", extended=True), load("real", extended=True), {}
SHOWN = (SP, "Plug-in", "Reciprocal extrapolation", "Kong-Valiant")
for fn in S.FUN:
    d, r = D[D.functional == fn], R[R.functional == fn]
    inside = (d.truth - d[SP]).abs() / d["hw0.9"] <= quantile((r.truth - r[SP]).abs() / r["hw0.9"], 0.9)
    errors = lambda x, ms=METHODS: {m: rmse(x[m] - x.truth) for m in ms}
    o = dict(
        populations=int(d["pop"].nunique()),
        rmse=errors(d, METHODS + ["original models"]),
        by_n={int(n): errors(x) for n, x in d.groupby("n")},
        by_depth={int(k): errors(x) for k, x in d.groupby("depth")},
        coverage=100 * float(inside.mean()),
        coverage50=100 * float(inside[d.n == 50].mean()),
        points={
            p: dict(
                cls=x.net.iloc[0],
                depth=int(x.depth.iloc[0]),
                truth=float(x.truth.iloc[0]),
                est={m: {int(n): [float(v[m].mean()), float(v[m].std())] for n, v in x.groupby("n")} for m in SHOWN},
            )
            for p, x in d.groupby("pop")
        },
    )
    # pairs of classes within a layer
    info = d.groupby("pop")[["truth", "depth", "net"]].first().sort_values(["depth", "net"])
    i, j = np.triu_indices(len(info), 1)
    dt = info.truth.values[i] - info.truth.values[j]
    k = (info.depth.values[i] == info.depth.values[j]) & (np.abs(dt) >= 0.05)
    i, j, dt = i[k], j[k], dt[k]
    close, A, acc = np.abs(dt) <= 0.2, {m: by_sample(d, m, info.index) for m in METHODS}, {}
    modes = {
        "equal": [(u, u) for u in range(4)],
        "different": [(u, v) for u in range(4) for v in range(4) if u != v],
        "equal50": [(0, 0)],
    }
    right = lambda X, pairs: np.mean([np.sign(X[i, u] - X[j, v]) == np.sign(dt)[:, None] for u, v in pairs], 0).mean(1)
    for mode, pairs in modes.items():
        for m in METHODS:
            ok = right(A[m], pairs)
            acc[f"{mode}|close|{m}"], acc[f"{mode}|all|{m}"] = 100 * float(ok[close].mean()), 100 * float(ok.mean())
        acc[f"{mode}|close|pairs"], acc[f"{mode}|all|pairs"] = int(close.sum()), len(dt)
    ok = right(
        A["Plug-in"], [(min(u, v), min(u, v)) for u, v in modes["different"]]
    )  # larger sample reduced to the size of the smaller one
    acc["common|close|Plug-in"], acc["common|all|Plug-in"] = 100 * float(ok[close].mean()), 100 * float(ok.mean())
    OUT[fn] = dict(o, ordering=acc)
    print(
        fn,
        "RMSE from 50 images",
        {m: round(o["by_n"][50][m], 3) for m in SHOWN},
        "closely matched classes ordered correctly at different sizes (%)",
        {m: round(acc[f"different|close|{m}"], 1) for m in SHOWN},
    )
save("classes", OUT)
