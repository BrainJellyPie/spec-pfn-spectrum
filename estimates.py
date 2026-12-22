"""Estimates of Spec-PFN and of the classical estimators for every sample of sample_features.py, with intervals.
usage: python estimates.py GROUP       (real, large, wide, neural, layers or classes)
Spec-PFN is the average of the mixed-prior and the closed-form model. For the real populations, the table also
contains the models with one component removed or changed (columns "component: ...") and the models of
training_size.py ("size: ..."). Output: results/<group>_estimates.csv.gz with one row per sample and quantity
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd

import specpfn_lib as S
from sample_features import FOLDER
from specpfn_model import LEVELS, closed_form_estimate

group, MOD = sys.argv[1], S.WORK + "/models"
load = lambda name: pickle.load(open(f"{MOD}/{name}.pkl", "rb"))
mixed, closed = load("mixed_prior"), load("closed_form")
z = np.load(f"{S.WORK}/features/{group}.npz", allow_pickle=True)
man, has = S.manifest(FOLDER.get(group, "pops_" + group)), np.isfinite(z["F"][:, 0])
F, E = z["F"][has], z["E"][has]
C = closed_form_estimate(closed, z["F4"][has], z["E4"][has])


def column(v):
    out = np.full(len(has), np.nan)
    out[has] = v
    return out


tables = []
for j, fn in enumerate(S.FUN):
    D = dict({k: z[k] for k in ("pop", "p", "N", "n", "rep", "grid")}, functional=fn, truth=z["truth"][:, j])
    D.update({k: [man[q][k] for q in z["pop"]] for k in ("set", "modality", "net", "depth") if k in man[z["pop"][0]]})
    a = mixed[j].predict(F, E)
    D["Spec-PFN"], D["Spec-PFN (mixed-prior model)"], D["Spec-PFN (closed-form model)"] = (
        column(v) for v in ((a + C[:, j]) / 2, a, C[:, j])
    )
    for level in LEVELS:
        D[f"hw{level}"] = column(
            mixed[j].half_width(F, E, level)
        )  # half-width of the interval with synthetic calibration
    D.update({b: column(E[:, k, j]) for k, b in enumerate(S.BANK)})
    D.update(
        {
            "Plug-in": z["plug"][:, j],
            "Nonlinear shrinkage": z["nls"][:, j],
            "Bootstrap bias correction": z["boot"][:, j],
            "Simulation-based inversion": z["inversion"][:, j],
        }
    )
    D["Reciprocal extrapolation"] = S.reciprocal(D["Plug-in"], D["Half-sample jackknife"], z["p"])
    if group == "real":
        D.update({"component: " + k: column(m.predict(F, E)) for k, m in load(f"components_{j}").items()})
        if j == 0:
            D.update({"size: " + k: column(m.predict(F, E)) for k, m in load("training_size").items()})
    tables.append(pd.DataFrame(D))
R = pd.concat(tables, ignore_index=True)
os.makedirs(S.RESULTS, exist_ok=True)
R.to_csv(f"{S.RESULTS}/{group}_estimates.csv.gz", index=False)
for fn, d in R[R.grid != "large"].groupby("functional") if group == "real" else R.groupby("functional"):
    e = {m: np.sqrt(np.nanmean((d[m] - d.truth) ** 2)) for m in ("Spec-PFN", "Plug-in")}
    print(group, fn, "RMSE", {m: round(v, 3) for m, v in e.items()})
