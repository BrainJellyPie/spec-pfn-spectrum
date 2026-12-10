"""Stage 3d: model variants chosen on the DEV real populations (NEW reported for confirmation), per functional.
  base      : dev-chosen prior mixture, ablation settings
  sizecap   : training tasks restricted to the evaluation size range (n <= 500, p <= 520)
  leaves31  : 31 leaves, learning rate 0.03, 1500 trees
  both      : sizecap + leaves31
  +closed   : average of the mixed-prior model and the closed-form model (from real_estimates.csv.gz, core grid)"""
import os, sys, glob, json, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np, pandas as pd
from lightgbm import LGBMRegressor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import specpfn_lib as S
from specpfn_model import ModelSpec

W = os.environ.get("SPEC_WORKDIR", "work")
GEN, MOD, RF = W + "/prior", W + "/models", W + "/realfeat"
MAN = {}
for f in sorted(glob.glob(W + "/pops/manifest_*.json")):
    MAN.update(json.load(open(f)))
files = sorted(glob.glob(f"{GEN}/main_*.npz"))
Z = [np.load(f) for f in files]
F = np.vstack([z["F"] for z in Z]); E = np.vstack([z["E"] for z in Z]); Y = np.vstack([z["Y"] for z in Z])
kind = np.concatenate([z["kind"] for z in Z]); nn = np.concatenate([z["n"] for z in Z]); pp = np.concatenate([z["p"] for z in Z])
batch = np.concatenate([np.full(len(z["Y"]), i) for i, z in enumerate(Z)])
train_all = batch < len(files) - 5


def prior_rows(share):
    cf_ = np.where(train_all & np.isin(kind, S.CF_KINDS))[0]
    fp_ = np.where(train_all & ~np.isin(kind, S.CF_KINDS))[0]
    k_ = int(round(share / (1 - share) * len(cf_))) if share < 0.99 else len(fp_)
    keep = np.random.default_rng(12345).choice(fp_, min(k_, len(fp_)), replace=False)
    m_ = np.zeros(len(Y), bool); m_[cf_] = True; m_[keep] = True
    return m_


SHARE = {0: 0.2, 1: 0.46}
RFt = {"dev": [], "new": []}
for fn in sorted(glob.glob(RF + "/*.npz")):
    z = np.load(fn, allow_pickle=True)
    m = (z["grid"] == "core")
    RFt[MAN[str(z["name"])]["set"]].append((z["F"][m], z["E"][m], z["truth"]))
AB = dict(n_estimators=1000, learning_rate=0.05, num_leaves=63, min_child_samples=30, subsample=0.8, subsample_freq=1,
          colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, n_jobs=1)
L31 = dict(AB, num_leaves=31, learning_rate=0.03, n_estimators=1500)
res = {}
t0 = time.time()
for j in (0, 1):
    base_rows = prior_rows(SHARE[j]) if SHARE[j] < 0.45 else train_all
    cap = base_rows & (nn <= 500) & (pp <= 520)
    for name, rows, params in (("base", base_rows, AB), ("sizecap", cap, AB), ("leaves31", base_rows, L31), ("both", cap, L31)):
        idx = np.where(rows)[0]
        r = np.sqrt(((E[idx][:, :, j] - Y[idx, j][:, None]) ** 2).mean(0))
        spec = ModelSpec(name, j, None, list(np.argsort(r)[:3]))
        X, m = spec.design(F[idx], E[idx])
        out = {}
        for seed in (0, 1):
            spec.models = [LGBMRegressor(**dict(params, random_state=seed)).fit(X, Y[idx, j] - m)]
            for st in ("dev", "new"):
                se = [np.mean((spec.predict(Fp, Ep) - tp[j]) ** 2) for Fp, Ep, tp in RFt[st]]
                out.setdefault(st, []).append(float(np.sqrt(np.mean(se))))
        res[f"{S.FUN[j]}|{name}"] = dict(dev=float(np.mean(out["dev"])), new=float(np.mean(out["new"])), n_train=int(len(idx)))
        print(f"{S.FUN[j]:20s} {name:9s} n={len(idx):6d} dev {res[f'{S.FUN[j]}|{name}']['dev']:.4f} new {res[f'{S.FUN[j]}|{name}']['new']:.4f}  {time.time() - t0:.0f}s", flush=True)
# average with the closed-form model (predictions from stage 5)
R = pd.read_csv("results/real_estimates.csv.gz")
if "Spec-PFN mixed-prior model" in R.columns:          # after stage 5, the mixed-prior model is kept under its own name
    R["Spec-PFN"] = R["Spec-PFN mixed-prior model"]
C = R[R.grid == "core"]
for j, fn in enumerate(S.FUN):
    Cj = C[C.functional == fn]
    for st in ("dev", "new"):
        Cs = Cj[Cj["set"] == st]
        a = ((Cs["Spec-PFN"] + Cs["Spec-PFN closed-form model"]) / 2 - Cs.truth) ** 2
        f_ = (Cs["Spec-PFN"] - Cs.truth) ** 2
        pl = (Cs["Spec-PFN closed-form model"] - Cs.truth) ** 2
        res.setdefault(f"{fn}|average of both models", {})[st] = float(np.sqrt(a.groupby(Cs["pop"]).mean().mean()))
        res.setdefault(f"{fn}|final", {})[st] = float(np.sqrt(f_.groupby(Cs["pop"]).mean().mean()))
        res.setdefault(f"{fn}|closed-form model", {})[st] = float(np.sqrt(pl.groupby(Cs["pop"]).mean().mean()))
    for k in ("final", "closed-form model", "average of both models"):
        print(f"{fn:20s} {k:22s} dev {res[f'{fn}|{k}']['dev']:.4f} new {res[f'{fn}|{k}']['new']:.4f}", flush=True)
json.dump(res, open(MOD + "/variants_dev_selection.json", "w"), indent=1)
