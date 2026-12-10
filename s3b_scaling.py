"""Stage 3b: training-set-size scaling with three random subsets per size (log effective rank, ablation settings).
Writes models/main_scaling.pkl (specs, applied to real data by s5) and main_scaling_synthetic.json."""
import os, sys, pickle, json, time, glob
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from lightgbm import LGBMRegressor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import specpfn_lib as S
from specpfn_model import ModelSpec, NB

W = os.environ.get("SPEC_WORKDIR", "work")
GEN, MOD = W + "/prior", W + "/models"
files = sorted(glob.glob(f"{GEN}/main_*.npz"))
Z = [np.load(f) for f in files]
F = np.vstack([z["F"] for z in Z]); E = np.vstack([z["E"] for z in Z]); Y = np.vstack([z["Y"] for z in Z])
batch = np.concatenate([np.full(len(z["Y"]), i) for i, z in enumerate(Z)])
nbt = len(files)
test = batch >= nbt - 3
train = batch < nbt - 5
kind = np.concatenate([z["kind"] for z in Z])
if os.environ.get("SPEC_FP_SHARE") is not None:       # same prior mixture as the final model (s3_train.py)
    share = float(os.environ["SPEC_FP_SHARE"].split(",")[0])
    cf_ = np.where(train & np.isin(kind, S.CF_KINDS))[0]
    fp_ = np.where(train & ~np.isin(kind, S.CF_KINDS))[0]
    k_ = int(round(share / (1 - share) * len(cf_))) if share < 0.99 else len(fp_)
    keep_fp = np.random.default_rng(12345).choice(fp_, min(k_, len(fp_)), replace=False)
    train = np.zeros(len(Y), bool); train[cf_] = True; train[keep_fp] = True
tr, te = np.where(train)[0], np.where(test)[0]
AB = dict(n_estimators=1000, learning_rate=0.05, num_leaves=63, min_child_samples=30, subsample=0.8, subsample_freq=1,
          colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, n_jobs=1)
t0 = time.time()
specs, res = {}, {}
for m_ in (1000, 2000, 4000, 8000, 16000, len(tr)):
    for s in range(3):
        rng = np.random.default_rng([m_, s])
        rows = np.sort(rng.choice(tr, m_, replace=False)) if m_ < len(tr) else tr
        r = np.sqrt(((E[rows][:, :, 0] - Y[rows, 0][:, None]) ** 2).mean(0))
        spec = ModelSpec("scale", 0, None, list(np.argsort(r)[:3]))
        X, m = spec.design(F[rows], E[rows])
        spec.models = [LGBMRegressor(**dict(AB, random_state=200 + s)).fit(X, Y[rows, 0] - m)]
        e = spec.predict(F[te], E[te]) - Y[te, 0]
        name = f"{m_}|{s}"
        specs[name] = spec
        res[name] = dict(tasks=int(m_), seed=s, rmse=float(np.sqrt((e ** 2).mean())))
        print(name, round(res[name]["rmse"], 4), f"{time.time() - t0:.0f}s", flush=True)
pickle.dump(specs, open(MOD + "/main_scaling.pkl", "wb"))
json.dump(res, open(MOD + "/main_scaling_synthetic.json", "w"), indent=1)
print("done")
