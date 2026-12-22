"""Population values of the 32 real populations: effective rank and d90, their extrapolation to an infinite data set, 2
v(N) - v(N/2) with the values v(N/2) averaged over four random halves, and the participation ratio. Output:
results/population_values.json
"""

import numpy as np

import specpfn_lib as S
from evaluation import save

rng, OUT, pr = np.random.default_rng(0), {}, {}


def eigenvalues(X):
    return np.clip(np.linalg.eigvalsh(np.cov(X, rowvar=False)), 0, None)[::-1]


for name, info in S.manifest().items():
    X = np.load(f"{S.WORK}/pops/{info['file']}").astype(np.float64)
    N, lam, halves = len(X), eigenvalues(X), []
    for _ in range(2):
        k = rng.permutation(N)
        halves += [S.funcs(eigenvalues(X[k[: N // 2]])), S.funcs(eigenvalues(X[k[N // 2 :]]))]
    v = S.funcs(lam)
    OUT[name] = dict(
        info,
        log_effective_rank=v[0],
        log_d90=v[1],
        extrapolated=(2 * v - np.mean(halves, 0)).tolist(),
        log_participation_ratio=float(np.log(lam.sum() ** 2 / (lam**2).sum())),
    )
r, q = (np.array([o[k] for o in OUT.values()]) for k in ("log_effective_rank", "log_participation_ratio"))
i, j = np.triu_indices(len(r), 1)
ratio = np.exp(q - r)
summary = dict(
    participation_ratio_to_effective_rank=[float(ratio.min()), float(ratio.max())],
    pairs_ordered_differently=float(np.mean(np.sign(r[i] - r[j]) != np.sign(q[i] - q[j]))),
)
print(summary)
save("population_values", dict(populations=OUT, summary=summary))
