"""Stage 3f: closed-form correction model. Generates 16,000 tasks from the closed-form prior (30 <= p <= 400, 30 <= n <= 500),
keeps the last 3,000 as held-out tasks and trains one LightGBM regressor per functional on the remaining 13,000.
Output: $SPEC_WORKDIR/models/closedform_model.pkl, used by stages 5b, 6, 8 and 8c."""
import os, sys, time, pickle, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
W = os.environ.get("SPEC_WORKDIR", "work")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cf_tasks as CF
from cf_features import FUN
from lightgbm import LGBMRegressor

NT = 16000
t0 = time.time()
parts = []
for c in range(NT // 1000):
    parts.append(CF.make_batch(81000 + c, 1000))
    if c % 4 == 3:
        print("generated", (c + 1) * 1000, "%.0fs" % (time.time() - t0), flush=True)
F = np.vstack([q[0] for q in parts]); E = np.vstack([q[1] for q in parts]); Y = np.vstack([q[2] for q in parts])
BASE = CF.BASE
N = len(Y)
trn = np.arange(0, N - 3000)
CEN = {}
for j, fn in enumerate(FUN):
    rm = pd.Series(np.sqrt(((E[trn][:, :, j] - Y[trn, j][:, None]) ** 2).mean(0)), index=BASE).sort_values()
    CEN[j] = [BASE.index(k) for k in rm.index[:3]]
    print(fn, "| anchor:", list(rm.index[:3]), flush=True)


def aug(F, E, j, cen):
    Ej = E[:, :, j]
    m = np.median(Ej[:, cen[j]], axis=1)
    return np.c_[F, Ej - m[:, None], m], m


models = []
for j in range(len(FUN)):
    X, m = aug(F[trn], E[trn], j, CEN)
    models.append(LGBMRegressor(n_estimators=1500, learning_rate=0.02, num_leaves=31, subsample=0.8, subsample_freq=1,
                                colsample_bytree=0.7, min_child_samples=20, verbose=-1, n_jobs=1).fit(X, Y[trn, j] - m))
os.makedirs(W + "/models", exist_ok=True)
pickle.dump((models, CEN), open(W + "/models/closedform_model.pkl", "wb"))
print("closed-form model trained in %.0fs" % (time.time() - t0), flush=True)
