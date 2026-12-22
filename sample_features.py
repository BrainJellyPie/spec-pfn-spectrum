"""Random samples of the populations: inputs of both correction models and the classical estimates.
usage: python sample_features.py GROUP
  real     32 real populations; 20 samples of 50 to 400 items, 10 samples of 25 and 800 items and, for the plug-in estimate and
           nonlinear shrinkage, 10 samples of 1,600 and 3,200 items
  large    the same populations; 10 samples of 1,600 items
  wide, neural       wide representations and neural recordings; 20 samples of 50 to 400 items
  layers, classes    layers of seven networks and single image classes; 6 samples of 50 to 400 items
A sample contains at most a quarter of the population. Output: <work>/features/<group>.npz with one row per sample.
"""

import os
import sys

import numpy as np

import closedform_prior as CF
import specpfn_lib as S

FOLDER = {"real": "pops", "large": "pops"}
MAIN = [(n, 20, "core") for n in (50, 100, 200, 400)]
SIZES = {
    "real": MAIN + [(25, 10, "edge"), (800, 10, "edge"), (1600, 10, "large"), (3200, 10, "large")],
    "large": [(1600, 10, "large")],
    "wide": MAIN,
    "neural": MAIN,
    "layers": [(n, 6, "core") for n in (50, 100, 200, 400)],
    "classes": [(n, 6, "core") for n in (50, 100, 200, 400)],
}
NF, NC, NB = 62, 72, len(S.BANK)
MISSING = dict(
    F=np.full(NF, np.nan),
    E=np.full((NB, 2), np.nan),
    F4=np.full(NC, np.nan),
    E4=np.full((NB, 3), np.nan),
    boot=np.full(2, np.nan),
    inversion=np.full(2, np.nan),
)


def sample_row(X, name, n, k, grid, group):
    """features and estimates of sample k of n items."""
    rng = S.stream(name, n, k)
    Xs = X[rng.choice(len(X), n, replace=False)]
    row = dict(MISSING, plug=S.funcs(S.spectrum(Xs)[0]), nls=S.nonlinear_shrinkage(Xs))
    if group == "real" and grid == "large":
        return row
    row["F"], row["E"] = S.estimators_features(Xs, rng)
    if grid == "core":
        row["boot"], row["inversion"] = S.bootstrap_bc(Xs, rng), S.sim_inversion(Xs, rng)
    row["F4"], row["E4"] = CF.estimators_features(Xs, S.stream(name, n, k, 11))
    return row


if __name__ == "__main__":
    group = sys.argv[1]
    folder, rows = FOLDER.get(group, "pops_" + group), []
    for name, info in sorted(S.manifest(folder).items()):
        if info["p"] < 8:
            continue
        X = np.load(f"{S.WORK}/{folder}/{info['file']}").astype(np.float64)
        truth = S.funcs(S.pop_truth(X))
        for n, samples, grid in SIZES[group]:
            for k in range(samples if n <= len(X) // 4 else 0):
                rows.append(
                    dict(
                        pop=name,
                        p=X.shape[1],
                        N=len(X),
                        n=n,
                        rep=k,
                        grid=grid,
                        truth=truth,
                        **sample_row(X, name, n, k, grid, group),
                    )
                )
        print(
            f"{name}: {len(X)} items, {X.shape[1]} units, effective rank {np.exp(truth[0]):.1f}, d90 {np.exp(truth[1]):.0f}",
            flush=True,
        )
    os.makedirs(S.WORK + "/features", exist_ok=True)
    np.savez(f"{S.WORK}/features/{group}.npz", **{key: np.array([r[key] for r in rows]) for key in rows[0]})
