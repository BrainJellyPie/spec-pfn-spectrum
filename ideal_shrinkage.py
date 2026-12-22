"""Ideal nonlinear shrinkage on the 32 real populations. The variance along every principal direction of a sample is
computed from the population covariance, and the remaining variance is distributed uniformly over the directions
without sample variance. Five samples per population and size. Output: results/ideal_shrinkage.csv.gz
"""

import numpy as np
import pandas as pd

import specpfn_lib as S

rows = []
for name, info in sorted(S.manifest().items()):
    X = np.load(f"{S.WORK}/pops/{info['file']}").astype(np.float64)
    N, p = X.shape
    C = np.cov(X, rowvar=False, bias=True)
    truth, total = S.funcs(S.pop_truth(X)), np.trace(C)
    for n in (50, 100, 200, 400):
        for k in range(5 if n <= N // 4 else 0):
            Xs = X[S.stream(name, n, k).choice(N, n, replace=False)]
            _, s, Vt = np.linalg.svd(Xs - Xs.mean(0), full_matrices=False)
            Vt = Vt[s > 1e-9 * s[0]]
            v = np.einsum("ij,jk,ik->i", Vt, C, Vt)
            if len(v) < p:
                v = np.r_[v, np.full(p - len(v), max(total - v.sum(), 0) / (p - len(v)))]
            e = S.funcs(np.maximum(v, 1e-14 * v.max()))
            rows += [
                dict(pop=name, n=n, rep=k, functional=fn, truth=truth[j], ideal=e[j]) for j, fn in enumerate(S.FUN)
            ]
pd.DataFrame(rows).to_csv(S.RESULTS + "/ideal_shrinkage.csv.gz", index=False)
