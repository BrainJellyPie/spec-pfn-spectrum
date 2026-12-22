"""Spec-PFN with the extended prior and with reciprocal extrapolation as a ninth classical estimate.
usage: python extended_models.py train [eight]       both correction models and the scale model, with the settings of the original models, on
                                                     the original training examples and those of extended_prior.py
       python extended_models.py evaluate [eight]    estimates and half-widths of the 90% intervals for all samples of 50 to 400 items
With "eight", the models use the eight classical estimates of the original models. Output:
<work>/models/extended[_eight].pkl and results/extended[_eight]_<group>.csv.gz
"""

import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

import specpfn_lib as S
from prior_data import GENERATOR_SHARE, PriorData
from specpfn_model import (
    TREES,
    TREES_SCALE,
    TREES_SMALL,
    ModelSpec,
    closed_form_estimate,
    most_accurate,
    quantile,
    with_reciprocal,
)
from train_closed_form import fit

task, nine = sys.argv[1], "eight" not in sys.argv[2:]
name = "extended" if nine else "extended_eight"
bank = with_reciprocal if nine else (lambda F, E: E)


def stack(pattern, *keys, last=None):
    Z = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f"{S.WORK}/prior/{pattern}_*.npz"))[:last]]
    return [np.concatenate([z[k] for z in Z]) for k in keys] + [
        np.concatenate([np.full(len(z["Y"]), i) for i, z in enumerate(Z)])
    ]


def train_mixed():
    """mixed-prior model; the last file of the extension joins the calibration examples."""
    D, (Fx, Ex, Yx, bx) = PriorData(), stack("extended_mixed", "F", "E", "Y")
    new, last = len(D.Y) + np.arange(len(bx)), bx.max()
    F, E, Y, batch = np.vstack([D.F, Fx]), np.vstack([D.E, Ex]), np.vstack([D.Y, Yx]), np.r_[D.batch, 100 + bx]
    cal, out = np.r_[D.cal, new[bx == last]], {}
    for j in (0, 1):
        rows = D.rows(GENERATOR_SHARE[j])
        c, g = rows[D.closed_form[rows]], rows[~D.closed_form[rows]]
        rows = np.sort(np.r_[c, g, new[bx < last]])
        spec = ModelSpec("extended", j, most_accurate(bank(F[rows], E[rows])[:, :, j], Y[rows, j]), reciprocal=nine)
        spec.fit(F[rows], E[rows], Y[rows, j], TREES, (0, 1, 2))
        # scale model from the errors of three-fold cross-validation; the folds consist of whole files, which keeps every population in one fold
        X, m = spec.design(F[rows], E[rows])
        fold, y, err = batch[rows] % 3, Y[rows, j] - m, np.zeros(len(rows))
        for k in range(3):
            err[fold == k] = (y - LGBMRegressor(**TREES_SMALL).fit(X[fold != k], y[fold != k]).predict(X))[fold == k]
        spec.scale_model = LGBMRegressor(**TREES_SCALE).fit(X, np.log(np.abs(err) + 1e-4))
        score = np.abs(Y[cal, j] - spec.predict(F[cal], E[cal])) / np.exp(
            spec.scale_model.predict(spec.design(F[cal], E[cal])[0])
        )
        spec.q, out[j] = {0.9: quantile(score, 0.9)}, spec
        print(
            S.FUN[j],
            len(rows),
            "training examples, anchor",
            [(S.BANK + ["Reciprocal extrapolation"])[k] for k in spec.cen],
        )
    return out


def train_closed():
    A, B = stack("closed_form", "F", "E", "Y"), stack("extended_closed_form", "F", "E", "Y")
    F, E, Y = (np.concatenate([a, b]) for a, b in zip(A[:3], B[:3]))
    print("closed-form model", len(Y), "training examples")
    return fit(F, bank(F, E), Y)


def evaluate(group, mixed, closed):
    z = np.load(f"{S.WORK}/features/{group}.npz", allow_pickle=True)
    k = z["grid"] == "core"
    F, E, F4, E4, T = (z[key][k] for key in ("F", "E", "F4", "E4", "truth"))
    C, tables = closed_form_estimate(closed, F4, E4, reciprocal=nine), []
    for j, fn in enumerate(S.FUN):
        a = mixed[j].predict(F, E)
        tables.append(
            pd.DataFrame(
                {
                    **{key: z[key][k] for key in ("pop", "p", "n", "rep")},
                    "functional": fn,
                    "truth": T[:, j],
                    "Spec-PFN": (a + C[:, j]) / 2,
                    "Spec-PFN (mixed-prior model)": a,
                    "Spec-PFN (closed-form model)": C[:, j],
                    "hw0.9": mixed[j].half_width(F, E, 0.9),
                }
            )
        )
        print(group, fn, "RMSE %.3f" % np.sqrt(((tables[-1]["Spec-PFN"] - T[:, j]) ** 2).mean()))
    pd.concat(tables).to_csv(f"{S.RESULTS}/{name}_{group}.csv.gz", index=False)


if task == "train":
    pickle.dump((train_mixed(), train_closed()), open(f"{S.WORK}/models/{name}.pkl", "wb"))
else:
    models = pickle.load(open(f"{S.WORK}/models/{name}.pkl", "rb"))
    for group in ("real", "wide", "neural", "layers", "classes"):
        if os.path.exists(f"{S.WORK}/features/{group}.npz"):
            evaluate(group, *models)
