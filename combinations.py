"""Simple combinations of the classical estimates on the 32 real populations: the anchor, a rule that switches between
two estimators, a least-squares fit on the classical estimates and a ridge regression on all inputs, both fitted on
the training examples of the mixed prior and also with reciprocal extrapolation as a ninth estimate. Output:
results/combinations.json
"""

import pickle

import numpy as np
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import specpfn_lib as S
from evaluation import rmse, save
from prior_data import PriorData
from specpfn_model import with_reciprocal

D = PriorData()
z = np.load(S.WORK + "/features/real.npz", allow_pickle=True)
k = z["grid"] == "core"
F, E, T, n, p = z["F"][k], z["E"][k], z["truth"][k], z["n"][k], z["p"][k]
Ft, Et, Yt = (v[D.train] for v in (D.F, D.E, D.Y))
models, OUT = pickle.load(open(S.WORK + "/models/mixed_prior.pkl", "rb")), {}
for j, fn in enumerate(S.FUN):
    cen, est = models[j].cen, lambda name: E[:, S.BANK.index(name), j]
    m, mt = np.median(E[:, cen, j], 1), np.median(Et[:, cen, j], 1)
    r = dict(
        anchor=rmse(m - T[:, j]),
        switching=rmse(np.where(n > p, est("Richardson extrapolation"), est("Kong-Valiant")) - T[:, j]),
    )
    for suffix, A, At in (
        ("", E, Et),
        (" and reciprocal extrapolation", with_reciprocal(F, E), with_reciprocal(Ft, Et)),
    ):
        a, at = A[:, :, j], At[:, :, j]
        g = make_pipeline(StandardScaler(), LinearRegression()).fit(at, Yt[:, j])
        r["linear, classical" + suffix] = rmse(g.predict(a) - T[:, j])
        g = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(
            np.c_[Ft, at - mt[:, None], mt], Yt[:, j] - mt
        )
        r["linear, all inputs" + suffix] = rmse(m + g.predict(np.c_[F, a - m[:, None], m]) - T[:, j])
    OUT[fn] = r
    print(fn, {key: round(v, 3) for key, v in r.items()})
save("combinations", OUT)
