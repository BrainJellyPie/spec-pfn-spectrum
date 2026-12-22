"""The correction trained on real samples instead of simulated examples: models trained on the samples of nine source
groups and evaluated on the tenth, for regression trees with different settings and for ridge regression. Output:
results/real_training.json
"""

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import specpfn_lib as S
from evaluation import rmse, save, source_group
from specpfn_model import most_accurate

SETTINGS = {
    "31 leaves": dict(num_leaves=31, min_child_samples=20),
    "15 leaves": dict(num_leaves=15, min_child_samples=20),
    "7 leaves": dict(num_leaves=7, min_child_samples=20),
    "depth 2": dict(num_leaves=4, max_depth=2, min_child_samples=20),
    "7 leaves, L2 penalty 30": dict(num_leaves=7, min_child_samples=100, reg_lambda=30.0),
    "one split": dict(num_leaves=2, min_child_samples=20),
}
TREES = dict(
    learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, n_jobs=1
)
z = np.load(S.WORK + "/features/real.npz", allow_pickle=True)
k = z["grid"] == "core"
F, E, T = z["F"][k], z["E"][k], z["truth"][k]
src, OUT = np.array([source_group(q) for q in z["pop"][k]]), {fn: {} for fn in S.FUN}
ridge = lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 4, 15)))
for j, fn in enumerate(S.FUN):
    y, names = T[:, j], [f"{trees} trees, {s}" for trees in (200, 600) for s in SETTINGS] + [
        "ridge, all inputs",
        "ridge, classical estimates",
    ]
    err = {name: np.zeros(len(y)) for name in names}
    for s in np.unique(src):
        a, b = src != s, src == s
        m = np.median(E[:, most_accurate(E[a][:, :, j], y[a]), j], 1)
        X = np.c_[F, E[:, :, j] - m[:, None], m]
        for trees in (200, 600):
            for setting, par in SETTINGS.items():
                fits = [
                    LGBMRegressor(**{**TREES, **par, "n_estimators": trees, "random_state": seed})
                    .fit(X[a], y[a] - m[a])
                    .predict(X[b])
                    for seed in range(2)
                ]
                err[f"{trees} trees, {setting}"][b] = m[b] + np.mean(fits, 0) - y[b]
        err["ridge, all inputs"][b] = ridge().fit(X[a], y[a]).predict(X[b]) - y[b]
        err["ridge, classical estimates"][b] = ridge().fit(E[a][:, :, j], y[a]).predict(E[b][:, :, j]) - y[b]
    OUT[fn] = {name: rmse(e) for name, e in err.items()}
    print(fn, {name: round(v, 3) for name, v in OUT[fn].items()})
save("real_training", OUT)
