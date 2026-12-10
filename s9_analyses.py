"""Stage 9: further analyses on the saved estimates.
Reads results/real_estimates.csv.gz, dinov2_estimates.csv.gz, n1600_estimates.csv.gz, the cached
populations and the prior examples; writes results/analyses.json.
  equal-n ordering of population pairs, per-population and p/n-stratified gains, anchor-only and linear stackings,
  switching rule, bootstrap over the ten source data sets, leave-one-source-out conformal calibration, per-population
  coverage, finite-population extrapolation of the estimands, participation ratio versus effective rank,
  DINOv2 and n = 1,600 results."""
import os, sys, glob, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import specpfn_lib as S
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import kendalltau

W = os.environ.get("SPEC_WORKDIR", "work")
RES = "results"
rng = np.random.default_rng(0)
rmse = lambda e: float(np.sqrt(np.mean(np.asarray(e) ** 2)))
CL = ["Plug-in", "Ledoit-Wolf", "OAS", "Nonlinear shrinkage", "Cross-validated PCA", "Half-sample jackknife", "Richardson extrapolation",
      "Kong-Valiant", "Bootstrap bias correction", "Simulation-based inversion"]
CEN = {"log effective rank": ["Kong-Valiant", "Ledoit-Wolf", "Cross-validated PCA"], "log d90": ["Richardson extrapolation", "Half-sample jackknife", "Cross-validated PCA"]}
REF = {"log effective rank": "Kong-Valiant", "log d90": "Simulation-based inversion"}


def src(p):
    for k, v in [("fashion", "Fashion-MNIST"), ("mnist", "MNIST"), ("covtype", "covertype"), ("letter", "letter"), ("ResNet", "ResNet-18"), ("MiniLM", "MiniLM"),
                 ("GloVe", "GloVe"), ("Gutenberg PPMI", "PPMI"), ("word2vec", "word2vec"), ("fastText", "fastText")]:
        if p.startswith(k):
            return v
    return p


RE = pd.read_csv(RES + "/real_estimates.csv.gz")
RE["Nonlinear shrinkage"] = RE["Nonlinear shrinkage (stable)"]          # stable evaluation (s10)
cc = RE[RE.grid == "core"].copy()
cc["src"] = cc["pop"].map(src)
OUT = {}

# ---- equal-n ordering of population pairs
M2 = ["Spec-PFN", "Plug-in", "Ledoit-Wolf", "Kong-Valiant", "Richardson extrapolation", "Simulation-based inversion"]
rows = []
for fn in S.FUN:
    for n in (50, 100, 200, 400):
        for rep, g in cc[(cc.functional == fn) & (cc.n == n)].groupby("rep"):
            T = g.truth.values; E = g[M2].values
            i, j = np.triu_indices(len(T), 1)
            dt = T[i] - T[j]
            ok = np.sign(E[i] - E[j]) == np.sign(dt)[:, None]
            rows += [(fn, n, abs(dt[k]), *ok[k]) for k in range(len(dt))]
P = pd.DataFrame(rows, columns=["fn", "n", "ad"] + M2)
P = P[P.ad >= 0.05]
P["band"] = pd.cut(P.ad, [0.05, 0.2, 0.5, 10], labels=["1.05-1.22", "1.22-1.65", ">1.65"], include_lowest=True)
OUT["ordering"] = {fn: {"all": P[P.fn == fn][M2].mean().to_dict(),
                        "bands": {str(b): g[M2].mean().to_dict() for b, g in P[P.fn == fn].groupby("band", observed=True)},
                        "close_by_n": {int(n): g[M2].mean().to_dict() for n, g in P[(P.fn == fn) & (P.band == "1.05-1.22")].groupby("n")}} for fn in S.FUN}

# ---- per-population, p/n strata, anchor, switching rule, source bootstrap, leave-one-source-out calibration
for fn in S.FUN:
    d = cc[cc.functional == fn].copy()
    d["anchor"] = d[CEN[fn]].median(axis=1)
    rule = np.where(d.n > d.p, d["Richardson extrapolation"], d["Kong-Valiant"])
    pp = d.groupby("pop").apply(lambda g: pd.Series({"spec": rmse(g["Spec-PFN"] - g.truth), "best": min(rmse(g[c] - g.truth) for c in CL),
                                                    "rich": rmse(g["Richardson extrapolation"] - g.truth)}))
    d["pnb"] = pd.cut(d.p / d.n, [0, 0.5, 1, 2, 100])
    strata = {str(b): {"spec": rmse(g["Spec-PFN"] - g.truth), "best": min(rmse(g[c] - g.truth) for c in CL),
                       "best_name": min(CL, key=lambda c: rmse(g[c] - g.truth)), "rich": rmse(g["Richardson extrapolation"] - g.truth),
                       "anchor": rmse(g["anchor"] - g.truth), "plug": rmse(g["Plug-in"] - g.truth)} for b, g in d.groupby("pnb", observed=True)}
    boot = {}
    for sub in ("all", "dev", "new"):
        dd = d if sub == "all" else d[d.set == sub]
        agg = dd.assign(es=(dd["Spec-PFN"] - dd.truth) ** 2, er=(dd[REF[fn]] - dd.truth) ** 2).groupby("src")[["es", "er"]].agg(["sum", "count"])
        Se, Re_, Ce = agg[("es", "sum")].values, agg[("er", "sum")].values, agg[("es", "count")].values
        rat = []
        for _ in range(4000):
            ix = rng.integers(0, len(Se), len(Se))
            rat.append(np.sqrt(Se[ix].sum() / Ce[ix].sum()) / np.sqrt(Re_[ix].sum() / Ce[ix].sum()))
        boot[sub] = [float(x) for x in np.quantile(rat, [0.025, 0.975])]
    loso = {}
    for lev in (0.5, 0.68, 0.8, 0.9, 0.95):
        hw = (d[f"hi{lev}"] - d[f"lo{lev}"]) / 2
        sc = (d.truth - (d[f"hi{lev}"] + d[f"lo{lev}"]) / 2).abs() / hw
        ins, wid, per = [], [], {}
        for s_ in d.src.unique():
            tr, te = sc[d.src != s_], d.src == s_
            f = np.sort(tr.values)[int(np.ceil((len(tr) + 1) * lev)) - 1]
            ok = sc[te] <= f
            ins.append(ok.values); wid.append((2 * hw[te] * f).values)
            per.update(d[te].assign(i=ok.values).groupby("pop").i.mean().to_dict())
        per = pd.Series(per)
        loso[lev] = dict(cov=float(np.concatenate(ins).mean()), width=float(np.median(np.concatenate(wid))), pmed=float(per.median()), pmin=float(per.min()))
    OUT[fn] = dict(anchor=rmse(d["anchor"] - d.truth), rule=rmse(rule - d.truth), spec=rmse(d["Spec-PFN"] - d.truth),
                   perpop_ratio_best=float((pp.spec / pp.best).median()), perpop_better_best=int((pp.spec < pp.best).sum()),
                   perpop_ratio_rich=float((pp.spec / pp.rich).median()), perpop_better_rich=int((pp.spec < pp.rich).sum()),
                   strata=strata, source_bootstrap=boot, loso=loso)

# ---- linear stackings fitted on the 25,000 training examples of the mixed prior, evaluated on the real core samples
Ftr, Etr, Ytr = [], [], []
for f in sorted(glob.glob(W + "/prior/main_*.npz"))[:25]:
    z = np.load(f, allow_pickle=True); Ftr.append(z["F"]); Etr.append(z["E"]); Ytr.append(z["Y"])
Ftr, Etr, Ytr = np.concatenate(Ftr), np.concatenate(Etr), np.concatenate(Ytr)
ok = np.isfinite(Ftr).all(1) & np.isfinite(Etr).all((1, 2)) & np.isfinite(Ytr).all(1)
Ftr, Etr, Ytr = Ftr[ok], Etr[ok], Ytr[ok]
real = []
for f in sorted(glob.glob(W + "/realfeat/*.npz")):
    z = np.load(f, allow_pickle=True)
    for i in np.where(z["grid"] == "core")[0]:
        real.append((str(z["name"]), z["F"][i], z["E"][i], z["truth"]))
Fr = np.array([r[1] for r in real]); Er = np.array([r[2] for r in real]); Tr = np.array([r[3] for r in real])
CI = {0: [7, 1, 4], 1: [6, 5, 4]}
OUT["linear"] = {}
for j, fn in enumerate(S.FUN):
    lb = make_pipeline(StandardScaler(), LinearRegression()).fit(Etr[:, :, j], Ytr[:, j])
    mt, mr = np.median(Etr[:, CI[j], j], 1), np.median(Er[:, CI[j], j], 1)
    la = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(np.c_[Ftr, Etr[:, :, j] - mt[:, None], mt], Ytr[:, j] - mt)
    OUT["linear"][fn] = dict(classical=rmse(lb.predict(Er[:, :, j]) - Tr[:, j]),
                             all_inputs=rmse(mr + la.predict(np.c_[Fr, Er[:, :, j] - mr[:, None], mr]) - Tr[:, j]))
OUT["kv_solution_share"] = float(np.mean(Fr[:, 55] > 0.5))

# ---- finite-population extrapolation and participation ratio
MAN = {}
for f in sorted(glob.glob(W + "/pops/manifest_*.json")):
    MAN.update(json.load(open(f)))
TR = {}
for name, info in MAN.items():
    X = np.load(W + "/pops/" + info["file"]).astype(np.float64)
    N = len(X)
    lam = np.clip(np.linalg.eigvalsh(np.cov(X, rowvar=False)), 0, None)[::-1]
    full = S.funcs(lam)
    halves = []
    for _ in range(2):
        idx = rng.permutation(N)
        for part in (idx[: N // 2], idx[N // 2:]):
            halves.append(S.funcs(np.clip(np.linalg.eigvalsh(np.cov(X[part], rowvar=False)), 0, None)[::-1]))
    TR[name] = dict(full=full, inf=2 * full - np.mean(halves, 0), pr=float(np.log(lam.sum() ** 2 / (lam ** 2).sum())))
OUT["finite_population"] = {}
for j, fn in enumerate(S.FUN):
    d = cc[cc.functional == fn].copy()
    d["tinf"] = d["pop"].map(lambda p: TR[p]["inf"][j])
    sh = np.array([TR[p]["inf"][j] - TR[p]["full"][j] for p in TR])
    OUT["finite_population"][fn] = dict(max_shift=float(np.abs(sh).max()), median_shift=float(np.median(np.abs(sh))),
                                        spec_finite=rmse(d["Spec-PFN"] - d.truth), spec_extrap=rmse(d["Spec-PFN"] - d.tinf),
                                        ref_finite=rmse(d[REF[fn]] - d.truth), ref_extrap=rmse(d[REF[fn]] - d.tinf))
pops = sorted(TR)
lpr = np.array([TR[p]["pr"] for p in pops]); ler = np.array([TR[p]["full"][0] for p in pops])
i, j = np.triu_indices(len(pops), 1)
pr_true = np.array([TR[r[0]]["pr"] for r in real])
OUT["participation_ratio"] = dict(ratio_min=float(np.exp(lpr - ler).min()), ratio_max=float(np.exp(lpr - ler).max()),
                                  discordant_pairs=float(np.mean(np.sign(lpr[i] - lpr[j]) != np.sign(ler[i] - ler[j]))),
                                  kendall_tau=float(kendalltau(lpr, ler)[0]), ustat_rmse=rmse(Fr[:, 46] - pr_true))

# ---- DINOv2 populations and n = 1,600
XD = pd.read_csv(RES + "/dinov2_estimates.csv.gz")
X16 = pd.read_csv(RES + "/n1600_estimates.csv.gz")
OUT["dinov2"], OUT["n1600"] = {}, {}
for fn in S.FUN:
    d = XD[(XD.functional == fn) & (XD.grid == "core")]
    r = {m: rmse(d[m] - d.truth) for m in ["Spec-PFN", "Spec-PFN (mixed-prior model)", "Spec-PFN (closed-form model)"] + CL}
    dd = cc[cc.functional == fn]
    hw0 = (dd["hi0.9"] - dd["lo0.9"]) / 2
    sc0 = (dd.truth - (dd["hi0.9"] + dd["lo0.9"]) / 2).abs() / hw0
    f = np.sort(sc0.values)[int(np.ceil((len(sc0) + 1) * 0.9)) - 1]
    sc = (d.truth - (d["hi0.9"] + d["lo0.9"]) / 2).abs() / ((d["hi0.9"] - d["lo0.9"]) / 2)
    r["coverage90_calibrated_on_32"] = float((sc <= f).mean())
    OUT["dinov2"][fn] = r
    d = X16[X16.functional == fn]
    OUT["n1600"][fn] = {m: rmse(d[m] - d.truth) for m in ["Spec-PFN", "Spec-PFN (mixed-prior model)", "Spec-PFN (closed-form model)", "Plug-in", "Ledoit-Wolf", "OAS",
                                                          "Nonlinear shrinkage", "Cross-validated PCA", "Half-sample jackknife", "Richardson extrapolation", "Kong-Valiant"]}
json.dump(OUT, open(RES + "/analyses.json", "w"), indent=1)
print(json.dumps({k: OUT[k] for k in ("linear", "participation_ratio", "kv_solution_share")}, indent=1))
