"""Closed-form correction model, trained on 13,000 examples of the closed-form prior (30 to 400 units, 30 to 500 items).
usage: python train_closed_form.py examples   the examples -> <work>/prior/closed_form_<number>.npz
       python train_closed_form.py train      one LightGBM regressor for each quantity -> <work>/models/closed_form.pkl
"""

import glob
import os
import pickle
import sys

import numpy as np

import closedform_prior as CF
import specpfn_lib as S
from specpfn_model import most_accurate

TREES = dict(
    n_estimators=1500,
    learning_rate=0.02,
    num_leaves=31,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.7,
    min_child_samples=20,
    verbose=-1,
    n_jobs=1,
)


def fit(F, E, Y, params=TREES):
    """(regressor, estimators of the anchor) for each quantity."""
    from lightgbm import LGBMRegressor

    out = []
    for j in range(2):
        cen = most_accurate(E[:, :, j], Y[:, j])
        m = np.median(E[:, cen, j], axis=1)
        out.append((LGBMRegressor(**params).fit(np.c_[F, E[:, :, j] - m[:, None], m], Y[:, j] - m), cen))
    return out


if __name__ == "__main__":
    os.makedirs(S.WORK + "/prior", exist_ok=True)
    os.makedirs(S.WORK + "/models", exist_ok=True)
    if sys.argv[1] == "examples":
        for number in range(13):
            F, E, Y, M = CF.make_examples(81000 + number, 1000)
            np.savez(f"{S.WORK}/prior/closed_form_{number:04d}.npz", F=F, E=E, Y=Y, kind=np.array([k[0] for k in M]))
    else:
        Z = [np.load(f) for f in sorted(glob.glob(S.WORK + "/prior/closed_form_*.npz"))]
        models = fit(*(np.concatenate([z[k] for z in Z]) for k in ("F", "E", "Y")))
        pickle.dump(models, open(S.WORK + "/models/closed_form.pkl", "wb"))
        print("estimators of the anchors", [[S.BANK[k] for k in cen] for _, cen in models])
