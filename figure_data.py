"""Numbers behind the figures and tables, computed from the estimate tables and the other results. Output:
results/figure_data.json
"""

import glob
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

import specpfn_lib as S
from evaluation import CLASSICAL, METHODS, SIZES, SP, load, rmse, source_group
from specpfn_model import LEVELS, quantile

MOD, PARTS, BANK = S.WORK + "/models", ("all", "dev", "test"), S.BANK + ["Reciprocal extrapolation"]
ER, D90 = S.FUN
R = load("real", core=False)
C = R[R.grid == "core"].reset_index(drop=True)
FD = {}
part = lambda d, p: d if p == "all" else d[d.set == p]
by_part = lambda d, m: {p: rmse(part(d, p)[m] - part(d, p).truth) for p in PARTS}
read = lambda path: json.load(open(path))

for name in ("comparisons", "layers", "classes", "combinations", "real_training", "population_values"):
    FD[name] = read(f"{S.RESULTS}/{name}.json")


def add_reciprocal(E, p):
    """bank estimates (examples x estimators) with reciprocal extrapolation as a further column."""
    return np.c_[E, S.reciprocal(E[:, 0], E[:, S.BANK.index("Half-sample jackknife")], p)]


# ---------------------------------------- 32 real populations
FD["populations"] = {
    q: dict(set=x.set.iloc[0], modality=x.modality.iloc[0], p=int(x.p.iloc[0]), N=int(x.N.iloc[0]))
    for q, x in C.groupby("pop")
}
FD["real"], FD["curves"], FD["sample_efficiency"] = {}, {}, {}
for fn in S.FUN:
    d = C[C.functional == fn]
    e2 = d[METHODS].sub(d.truth, axis=0) ** 2
    per = np.sqrt(e2.groupby(d["pop"]).mean())
    r = dict(
        rmse={m: by_part(d, m) for m in METHODS},
        per_population={q: per.loc[q].to_dict() for q in per.index},
        most_accurate=per[CLASSICAL].idxmin(axis=1).to_dict(),
    )
    r["strongest"] = min(CLASSICAL, key=lambda m: r["rmse"][m]["all"])
    x = R[R.functional == fn]
    r["rmse_by_n"] = {
        m: {
            int(n): rmse((v[m] - v.truth).dropna()) for n, v in x.groupby("n") if n <= 800 and v[m].notna().mean() > 0.9
        }
        for m in METHODS
    }
    best = (per[CLASSICAL] ** 2).min(axis=1)
    r["ideal_choice"] = float(np.sqrt(best.mean()))
    r["per_population_ratio"] = {
        k: [float(np.median(per[SP] / ref)), int((per[SP] < ref).sum())]
        for k, ref in (
            ("Kong-Valiant", per["Kong-Valiant"]),
            ("Reciprocal extrapolation", per["Reciprocal extrapolation"]),
            ("most accurate", np.sqrt(best)),
        )
    }
    cen = pickle.load(open(MOD + "/mixed_prior.pkl", "rb"))[S.FUN.index(fn)].cen
    x = d.assign(
        anchor=d[[S.BANK[k] for k in cen]].median(axis=1),
        group=pd.cut(d.p / d.n, [0, 0.5, 1, 2, 100], labels=["<=0.5", "0.5-1", "1-2", ">2"]),
    )
    r["by_ratio"] = {
        g: dict(samples=len(v), **{m: rmse(v[m] - v.truth) for m in METHODS + ["anchor"]})
        for g, v in x.groupby("group", observed=True)
    }
    inf = d["pop"].map(
        {q: v["extrapolated"][S.FUN.index(fn)] for q, v in FD["population_values"]["populations"].items()}
    )
    r["rmse_extrapolated"] = {m: rmse(d[m] - inf) for m in METHODS}
    FD["real"][fn] = r

SHOWN = [
    "Plug-in",
    "Nonlinear shrinkage",
    "Ledoit-Wolf",
    "Kong-Valiant",
    "Reciprocal extrapolation",
    "Richardson extrapolation",
]
for q, x in R[R.functional == ER].groupby("pop"):
    curves = {
        m: {
            int(n): [float(v[m].mean()), float(v[m].std()), rmse(v[m] - v.truth)]
            for n, v in x.groupby("n")
            if v[m].notna().any()
        }
        for m in [SP] + SHOWN
    }
    FD["curves"][q] = dict(truth=float(x.truth.iloc[0]), curves=curves)
    # sample size at which a classical estimator reaches the RMSE of Spec-PFN at n0, by interpolation on logarithmic axes
    out = {}
    for n0 in (50, 100, 200):
        if n0 not in curves[SP]:
            continue
        target, out[n0] = curves[SP][n0][2], {}
        for m in SHOWN:
            n = np.array(sorted(curves[m]))
            e = np.array([curves[m][k][2] for k in n])
            hit = np.where(e <= target)[0]
            if len(hit) == 0:
                out[n0][m] = [float(n.max()), True]  # not reached: the largest size is a lower bound
            elif hit[0] == 0:
                out[n0][m] = [float(n[0]), False]
            else:
                k = hit[0]
                t = np.log(e[k - 1] / target) / np.log(e[k - 1] / e[k])
                out[n0][m] = [float(np.exp(np.log(n[k - 1]) + t * np.log(n[k] / n[k - 1]))), False]
    FD["sample_efficiency"][q] = out

# ---------------------------------------- models and components
FD["models"] = {
    fn: {m: by_part(d, m) for m in (SP, "Spec-PFN (mixed-prior model)", "Spec-PFN (closed-form model)")}
    for fn, d in C.groupby("functional")
}
FD["components"], FD["held_out"] = {}, {}
Z = np.load(MOD + "/mixed_prior_synthetic_test.npz", allow_pickle=True)
ET = np.stack([add_reciprocal(Z["E"][:, :, j], Z["p"]) for j in (0, 1)], -1)
for j, fn in enumerate(S.FUN):
    d, res = C[C.functional == fn], read(f"{MOD}/components_{j}.json")
    FD["components"][fn] = {
        k: dict(by_part(d, "component: " + k), synthetic=v["rmse"]) for k, v in res["synthetic"].items()
    }
    FD["held_out"][fn] = {}
    for g, v in res["held_out"].items():
        k = np.isin(Z["kind"], S.FAMILY_GROUPS[g])
        e = np.sqrt(((ET[k][:, :, j] - Z["Y"][k, j][:, None]) ** 2).mean(0))
        FD["held_out"][fn][g] = dict(
            v,
            best_classical=float(e.min()),
            best_name=BANK[int(np.argmin(e))],
            real=FD["components"][fn]["without " + g]["all"],
        )
d, T = C[C.functional == ER], read(MOD + "/training_size.json")
sizes = sorted({v["examples"] for v in T.values()})
values = {"synthetic": lambda k: T[k]["rmse"], "real": lambda k: rmse(d["size: " + k] - d.truth)}
FD["training_size"] = dict(examples=sizes, subsets=[FD["components"][ER][f"subset {s}"]["all"] for s in range(5)])
for key, f in values.items():
    v = [[f(k) for k in T if T[k]["examples"] == m] for m in sizes]
    FD["training_size"].update({key: [float(np.mean(x)) for x in v], key + "_sd": [float(np.std(x)) for x in v]})
FD["generator_share"] = read(MOD + "/generator_share.json")

# ---------------------------------------- coverage of the conformal intervals
FD["coverage"] = {}
for fn, d in C.groupby("functional"):
    e, src, o = (
        (d[SP] - d.truth).abs(),
        d["pop"].map(source_group),
        {"synthetic": {}, "dev": {}, "test": {}, "other sources": {}},
    )
    for level in LEVELS:
        w = d[f"hw{level}"]
        o["synthetic"][level] = dict(
            {p: float((e <= w)[part(d, p).index].mean()) for p in PARTS}, width=float(2 * w.median())
        )
        s = e / w
        for cal, other in (("dev", "test"), ("test", "dev")):  # calibrated on one set and evaluated on the other
            k, x = quantile((e / d["hw0.9"])[d.set == cal], level), d.set == other
            o[cal][level] = dict(
                coverage=float((e / d["hw0.9"] <= k)[x].mean()), width=float(2 * k * d["hw0.9"][x].median())
            )
        h = w * src.map({g: quantile(s[src != g], level) for g in src.unique()})
        o["other sources"][level] = dict(coverage=float((e <= h).mean()), width=float(2 * h.median()))
    FD["coverage"][fn] = o

# ---------------------------------------- synthetic test examples and bias maps
FD["synthetic"], ratio, edges = {}, np.log(Z["p"] / Z["n"]), [-np.inf, -1.5, -0.5, 0.5, 1.5, np.inf]
for j, fn in enumerate(S.FUN):
    e = np.c_[Z[f"pred{j}"], ET[:, :, j]] - Z["Y"][:, [j]]
    row = lambda k: {m: rmse(e[k, q]) for q, m in enumerate([SP] + BANK)}
    FD["synthetic"][fn] = dict(
        all=row(slice(None)),
        by_family={g: row(Z["kind"] == g) for g in sorted(set(Z["kind"]))},
        coverage=float(((Z[f"lo{j}"] <= Z["Y"][:, j]) & (Z["Y"][:, j] <= Z[f"hi{j}"])).mean()),
        by_ratio=[
            dict(row((ratio >= a) & (ratio < b)), ratio=float(np.exp(np.median(ratio[(ratio >= a) & (ratio < b)]))))
            for a, b in zip(edges[:-1], edges[1:])
        ],
    )
P = np.load(S.RESULTS + "/bias_maps.npz")
B = np.concatenate(
    [
        P["bank"],
        add_reciprocal(P["bank"].reshape(-1, len(S.BANK)), int(P["p"]))[:, -1].reshape(P["spec"].shape)[..., None],
    ],
    -1,
)
err = np.concatenate([P["spec"][..., None], B], -1) - P["truth"][:, None, None, None]
FD["bias_maps"] = dict(
    ns=P["ns"].tolist(),
    exponents=P["exponents"].tolist(),
    p=int(P["p"]),
    rmse={m: rmse(err[..., q]) for q, m in enumerate([SP] + BANK)},
    bias={m: err[..., ([SP] + BANK).index(m)].mean(2).tolist() for m in (SP, "Plug-in", "Nonlinear shrinkage")},
)

# ---------------------------------------- applications
A = pd.read_csv(S.RESULTS + "/applications_estimates.csv.gz", dtype={"state": str})
A = A[A.functional == ER]
samples = lambda x, m, states: np.stack(
    [x[x.state == s].sort_values("rep")[m].values for s in states]
)  # state x sample
d = A[A.app == "depth"]
FD["depth"] = {
    m: {int(n): float((x[m] - x.truth).groupby(x.state).mean().abs().mean()) for n, x in d.groupby("n")}
    for m in METHODS
}
d = A[A.app == "dynamics"]
states, truth = list(d.state.unique()), d.groupby("state").truth.first()
FD["dynamics"] = dict(
    steps=sorted({int(s.split("|")[1]) for s in states}),
    rmse={m: {int(n): rmse(x[m] - x.truth) for n, x in d.groupby("n")} for m in METHODS},
    tau={
        m: {
            int(n): float(np.mean([kendalltau(truth[states], v).statistic for v in samples(x, m, states).T]))
            for n, x in d.groupby("n")
        }
        for m in METHODS
    },
)
H1 = [f"H1|{s}" for s in FD["dynamics"]["steps"]]
FD["dynamics"]["layer 1"] = dict(
    truth=truth[H1].tolist(),
    estimates={m: samples(d[d.n == 100], m, H1).tolist() for m in (SP, "Plug-in", "Kong-Valiant")},
)


def diversity(d):
    """RMSE of the log Vendi score and pairs of sets ordered correctly, for random pairs with random sample sizes and
    samples.
    """
    states, sizes, rng = list(d.state.unique()), sorted(d.n.unique()), np.random.default_rng(5)
    V = {(s, n): x.sort_values("rep")[METHODS].values for (s, n), x in d.groupby(["state", "n"])}
    truth, ok = d.groupby("state").truth.first(), {"equal": [], "different": []}
    for _ in range(20000):
        a, b = rng.choice(len(states), 2, replace=False)
        na, nb = rng.choice(sizes), rng.choice(sizes)
        dt = truth[states[a]] - truth[states[b]]
        if abs(dt) < 0.05:
            continue
        ia, ib = rng.integers(12), rng.integers(12)
        ok["equal" if na == nb else "different"].append(
            np.sign(V[states[a], na][ia] - V[states[b], nb][ib]) == np.sign(dt)
        )
    return dict(
        rmse={
            m: dict({int(n): rmse(x[m] - x.truth) for n, x in d.groupby("n")}, all=rmse(d[m] - d.truth))
            for m in METHODS
        },
        pairs={k: len(v) for k, v in ok.items()},
        ordered={k: dict(zip(METHODS, np.mean(v, 0).tolist())) for k, v in ok.items()},
        sets={
            s: dict(
                truth=float(truth[s]),
                estimates={m: {int(n): float(v[m].mean()) for n, v in x.groupby("n")} for m in (SP, "Plug-in")},
            )
            for s, x in d.groupby("state", sort=False)
        },
    )


FD["vendi"], FD["generated"] = diversity(A[A.app == "vendi"]), diversity(A[A.app == "generated"])

# ---------------------------------------- further results
FD["large_samples"] = {
    fn: {
        m: rmse(d[m] - d.truth)
        for m in METHODS + ["Spec-PFN (mixed-prior model)", "Spec-PFN (closed-form model)"]
        if d[m].notna().all()
    }
    for fn, d in load("large", core=False).groupby("functional")
}
I = (
    pd.read_csv(S.RESULTS + "/ideal_shrinkage.csv.gz")
    .drop(columns="truth")
    .merge(C, on=["pop", "n", "rep", "functional"])
)
FD["ideal_shrinkage"] = {
    fn: {
        k: {
            m: [rmse(x[c] - x.truth), float((x[c] - x.truth).mean()), 100 * float((x[c] > x.truth).mean())]
            for m, c in (("Ideal", "ideal"), ("Nonlinear shrinkage",) * 2, ("Plug-in",) * 2, (SP, SP))
        }
        for k, x in (("all", d), ("p <= n", d[d.p <= d.n]), ("p > n", d[d.p > d.n]))
    }
    for fn, d in I.groupby("functional")
}
if os.path.exists(S.WORK + "/quest/quest_estimates.csv"):
    Q = pd.read_csv(S.WORK + "/quest/quest_estimates.csv").rename(columns={"log_effective_rank": ER, "log_d90": D90})
    Q = (
        pd.read_csv(S.WORK + "/quest/index.csv")
        .merge(Q, on=["i", "n", "rep", "p"])
        .melt(["pop", "n", "rep"], S.FUN, "functional", "QuEST function")
    )
    Q = Q.dropna().merge(C, on=["pop", "n", "rep", "functional"])
    FD["quest"] = {
        fn: dict(samples=len(d), rmse={m: by_part(d, m) for m in [SP, "QuEST function"] + CLASSICAL})
        for fn, d in Q.groupby("functional")
    }
FD["wide"], FD["neural"], FD["extended"] = {}, {}, {}
for group in ("wide", "neural"):
    D, cal = load(group, extended=True), load("real", extended=True)
    score = lambda x: (x.truth - x[SP]).abs() / x["hw0.9"]
    for fn, d in D.groupby("functional"):
        names = list(d["pop"].unique())
        FD[group][fn] = dict(
            populations=names,
            truth=[float(np.exp(d[d["pop"] == q].truth.iloc[0])) for q in names],
            rmse={
                m: [rmse(x[m] - x.truth) for x in [d] + [d[d["pop"] == q] for q in names]]
                for m in METHODS + ["original models"]
            },
            coverage_real=100 * float((score(d) <= quantile(score(cal[cal.functional == fn]), 0.9)).mean()),
            coverage_same=100
            * float(
                np.mean(
                    np.concatenate([score(d[d["pop"] == q]) <= quantile(score(d[d["pop"] != q]), 0.9) for q in names])
                )
            ),
        )
for name in ("extended", "extended_eight"):
    for f in sorted(glob.glob(f"{S.RESULTS}/{name}_[!e]*.csv.gz")):
        x = pd.read_csv(f)
        FD["extended"].setdefault(name, {})[os.path.basename(f)[len(name) + 1 : -7]] = {
            fn: rmse(d[SP] - d.truth) for fn, d in x.groupby("functional")
        }
json.dump(FD, open(S.RESULTS + "/figure_data.json", "w"))
print("Strongest classical estimators", {fn: FD["real"][fn]["strongest"] for fn in S.FUN})
