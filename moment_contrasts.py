"""Kong-Valiant estimator from n - 1 random orthonormal contrasts of the n items, which have mean zero and the covariance
of the population, compared with the estimator from the centered items; samples as in sample_features.py. Output:
results/moment_contrasts.csv.gz
"""

import numpy as np
import pandas as pd

import specpfn_lib as S
from evaluation import load, rmse

rows = []
for name, info in sorted(S.manifest().items()):
    X = np.load(f"{S.WORK}/pops/{info['file']}").astype(np.float64)
    for n in (50, 100, 200, 400):
        for k in range(20 if n <= len(X) // 4 else 0):
            Xs = X[S.stream(name, n, k).choice(len(X), n, replace=False)]
            Q = np.linalg.qr(np.c_[np.ones(n), np.random.default_rng([20, n, k]).standard_normal((n, n - 1))])[0][:, 1:]
            lam = S.kv_spectrum(Q.T @ Xs)
            e = S.funcs(np.maximum(lam, 1e-14 * lam.max())) if lam is not None else (np.nan, np.nan)
            rows += [dict(pop=name, n=n, rep=k, functional=fn, contrasts=e[j]) for j, fn in enumerate(S.FUN)]
K = pd.DataFrame(rows)
K.to_csv(S.RESULTS + "/moment_contrasts.csv.gz", index=False)
D = load("real").merge(K, on=["pop", "n", "rep", "functional"])
D["contrasts"] = D["contrasts"].fillna(D["Richardson extrapolation"])  # no solution of the linear program
for fn, d in D.groupby("functional"):
    print(
        fn,
        "RMSE from contrasts %.3f, from centered items %.3f"
        % (rmse(d.contrasts - d.truth), rmse(d["Kong-Valiant"] - d.truth)),
    )
