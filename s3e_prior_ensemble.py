"""Stage 3e: prior ensemble with one feature pipeline. A second model with the mixed-prior features, trained on a closed-form
prior over the closed-form size range, is averaged with the mixed-prior model; compared on DEV (selection) and NEW
(confirmation) with the average of the mixed-prior and the closed-form models."""
import os, sys, glob, json, time, zlib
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
cfm = train_all & np.isin(kind, S.CF_KINDS)
AB = dict(n_estimators=1000, learning_rate=0.05, num_leaves=63, min_child_samples=30, subsample=0.8, subsample_freq=1,
          colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, n_jobs=1)
R = pd.read_csv("results/real_estimates.csv.gz")
if "Spec-PFN mixed-prior model" in R.columns:          # after stage 5, the mixed-prior model is kept under its own name
    R["Spec-PFN"] = R["Spec-PFN mixed-prior model"]
C = R[R.grid == "core"][["pop", "set", "n", "rep", "functional", "truth", "Spec-PFN", "Spec-PFN closed-form model"]].copy()
rows_real = []
for fn in sorted(glob.glob(RF + "/*.npz")):
    z = np.load(fn, allow_pickle=True)
    m = z["grid"] == "core"
    rows_real.append((str(z["name"]), z["n"][m], z["rep"][m], z["F"][m], z["E"][m]))
out = {}
for name, mask in (("closed-form, closed-form size range", cfm & (nn <= 500) & (pp <= 400) & (nn >= 30) & (pp >= 30)), ("closed-form, all sizes", cfm)):
    idx = np.where(mask)[0]
    for j, fnc in enumerate(S.FUN):
        r = np.sqrt(((E[idx][:, :, j] - Y[idx, j][:, None]) ** 2).mean(0))
        spec = ModelSpec(name, j, None, list(np.argsort(r)[:3]))
        X, m = spec.design(F[idx], E[idx])
        spec.models = [LGBMRegressor(**dict(AB, random_state=0)).fit(X, Y[idx, j] - m)]
        recs = []
        for pop, n_, r_, Fp, Ep in rows_real:
            recs.append(pd.DataFrame(dict(pop=pop, n=n_, rep=r_, functional=fnc, second=spec.predict(Fp, Ep))))
        P = C[C.functional == fnc].merge(pd.concat(recs), on=["pop", "n", "rep", "functional"])
        for st in ("dev", "new"):
            Ps = P[P["set"] == st]
            g = lambda col: float(np.sqrt(((col - Ps.truth) ** 2).groupby(Ps["pop"]).mean().mean()))
            out[f"{fnc}|{name}|{st}"] = dict(second=g(Ps["second"]), avg=g((Ps["Spec-PFN"] + Ps["second"]) / 2),
                                             final=g(Ps["Spec-PFN"]), closedform_avg=g((Ps["Spec-PFN"] + Ps["Spec-PFN closed-form model"]) / 2))
            print(f"{fnc:20s} {name:32s} {st}: second {out[f'{fnc}|{name}|{st}']['second']:.4f}  final+second {out[f'{fnc}|{name}|{st}']['avg']:.4f}  "
                  f"final {out[f'{fnc}|{name}|{st}']['final']:.4f}  average of both {out[f'{fnc}|{name}|{st}']['closedform_avg']:.4f}  n_train={len(idx)}", flush=True)
json.dump(out, open(MOD + "/prior_ensemble_dev_selection.json", "w"), indent=1)
