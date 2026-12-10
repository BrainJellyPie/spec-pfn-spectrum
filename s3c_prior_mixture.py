"""Stage 3c: choose the share of finite-population (deep-network / CNN / tabular) tasks in the prior on the DEV real
populations only; the NEW populations are reported for confirmation. Both functionals, ablation settings, 2 seeds per share."""
import os, sys, glob, json, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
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
kind = np.concatenate([z["kind"] for z in Z])
batch = np.concatenate([np.full(len(z["Y"]), i) for i, z in enumerate(Z)])
tr = np.where(batch < len(files) - 5)[0]
cf, fp = tr[np.isin(kind[tr], S.CF_KINDS)], tr[~np.isin(kind[tr], S.CF_KINDS)]
# real core-grid features
RFt = {"dev": [], "new": []}
for fn in sorted(glob.glob(RF + "/*.npz")):
    z = np.load(fn, allow_pickle=True)
    m = (z["grid"] == "core")
    RFt[MAN[str(z["name"])]["set"]].append((z["F"][m], z["E"][m], z["truth"]))
AB = dict(n_estimators=1000, learning_rate=0.05, num_leaves=63, min_child_samples=30, subsample=0.8, subsample_freq=1,
          colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, n_jobs=1)
t0 = time.time()
res = {}
for share in (0.0, 0.1, 0.2, 0.3, len(fp) / len(tr)):
    for seed in (0, 1):
        rng = np.random.default_rng([int(share * 1000), seed])
        k = int(round(share / (1 - share) * len(cf))) if share < 0.99 else len(fp)
        rows = np.sort(np.r_[cf, rng.choice(fp, min(k, len(fp)), replace=False)])
        out = {}
        for j in (0, 1):
            r = np.sqrt(((E[rows][:, :, j] - Y[rows, j][:, None]) ** 2).mean(0))
            spec = ModelSpec("mix", j, None, list(np.argsort(r)[:3]))
            X, m = spec.design(F[rows], E[rows])
            spec.models = [LGBMRegressor(**dict(AB, random_state=seed)).fit(X, Y[rows, j] - m)]
            for st in ("dev", "new"):
                se = [np.mean((spec.predict(Fp, Ep) - tp[j]) ** 2) for Fp, Ep, tp in RFt[st]]
                out[f"{S.FUN[j]}|{st}"] = float(np.sqrt(np.mean(se)))
        res[f"{share:.3f}|{seed}"] = dict(share=float(share), seed=seed, n_train=int(len(rows)), **out)
        print(f"share {share:.2f} seed {seed} n={len(rows)}  " + "  ".join(f"{k_}: {v:.4f}" for k_, v in out.items()) + f"  {time.time() - t0:.0f}s", flush=True)
json.dump(res, open(MOD + "/prior_mixture_selection.json", "w"), indent=1)
shares = sorted({v["share"] for v in res.values()})
score = {s_: np.mean([(v[f"{S.FUN[0]}|dev"] + v[f"{S.FUN[1]}|dev"]) / 2 for v in res.values() if v["share"] == s_]) for s_ in shares}
best = min(score, key=score.get)
print("dev score by share (mean of the two functionals, 2 seeds):", {f"{k:.2f}": round(v, 4) for k, v in score.items()}, "-> chosen share", round(best, 3))
json.dump(dict(score={f"{k:.3f}": v for k, v in score.items()}, chosen=best), open(MOD + "/prior_mixture_choice.json", "w"), indent=1)
