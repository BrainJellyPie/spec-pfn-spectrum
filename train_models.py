"""Mixed-prior model, Vendi model and the models with one component removed or changed.
usage: python train_models.py mixed          mixed-prior model of both quantities with the scale model and the conformal quantiles
       python train_models.py vendi          model for the Vendi score
       python train_models.py components J   models with one component removed or changed, random training subsets and held-out
                                             families for quantity J (0: log effective rank, 1: log d90)
Output: <work>/models/<name>.pkl and the results on the synthetic test examples
"""

import json
import os
import pickle
import sys

import numpy as np
from lightgbm import LGBMRegressor

import specpfn_lib as S
from prior_data import GENERATOR_SHARE, PriorData
from specpfn_model import (
    GROUPS,
    LEVELS,
    TREES,
    TREES_SCALE,
    TREES_SMALL,
    ModelSpec,
    estimate_columns,
    most_accurate,
    quantile,
)

task, MOD = sys.argv[1], S.WORK + "/models"
os.makedirs(MOD, exist_ok=True)
D = PriorData("vendi" if task == "vendi" else "mixed")
F, E, Y, te = D.F, D.E, D.Y, D.test
rmse = lambda e: float(np.sqrt(np.mean(e**2)))
NLS = S.BANK.index("Nonlinear shrinkage")


def anchor(rows, j, keep=None):
    return most_accurate(E[rows][:, :, j], Y[rows, j], keep)


def fit(spec, rows, params, seeds=(0,)):
    return spec.fit(F[rows], E[rows], Y[rows, spec.j], params, seeds)


def train_main():
    out, res = {}, dict(Y=Y[te], E=E[te].copy(), kind=D.kind[te], n=D.n[te], p=D.p[te])
    res["E"][:, NLS] = D.nls[te]  # nonlinear shrinkage as a comparison method
    for j in ((0,) if task == "vendi" else (0, 1)):
        rows = D.train if task == "vendi" else D.rows(GENERATOR_SHARE[j])
        cen = anchor(rows, j)
        spec = fit(ModelSpec("Spec-PFN", j, cen), rows, TREES, seeds=(0, 1, 2))
        # scale model, trained on the errors of three-fold cross-validation
        fold = np.unique(D.batch[rows] * 100000 + np.arange(len(rows)) // 4, return_inverse=True)[1] % 3
        err = np.zeros(len(rows))
        for k in range(3):
            a, b = rows[fold != k], rows[fold == k]
            err[fold == k] = Y[b, j] - fit(ModelSpec("fold", j, cen), a, TREES_SMALL).predict(F[b], E[b])
        spec.scale_model = LGBMRegressor(**TREES_SCALE).fit(
            spec.design(F[rows], E[rows])[0], np.log(np.abs(err) + 1e-4)
        )
        c = D.cal
        score = np.abs(Y[c, j] - spec.predict(F[c], E[c])) / np.exp(
            spec.scale_model.predict(spec.design(F[c], E[c])[0])
        )
        spec.q = {level: quantile(score, level) for level in LEVELS}
        res[f"pred{j}"] = spec.predict(F[te], E[te])
        res[f"lo{j}"], res[f"hi{j}"] = spec.interval(F[te], E[te], 0.9)
        inside = (Y[te, j] >= res[f"lo{j}"]) & (Y[te, j] <= res[f"hi{j}"])
        print(
            f"{S.FUN[j]}: anchor {[S.BANK[k] for k in cen]}, {len(rows)} examples, synthetic RMSE {rmse(res[f'pred{j}'] - Y[te, j]):.3f}, coverage of 90% intervals {inside.mean():.3f}"
        )
        out[j] = spec
    name = "vendi" if task == "vendi" else "mixed_prior"
    pickle.dump(out, open(f"{MOD}/{name}.pkl", "wb"))
    np.savez(f"{MOD}/{name}_synthetic_test.npz", **res)


def without(*groups, drop=()):
    """positions of the features outside the given groups."""
    drop = set(drop).union(*(GROUPS[g].tolist() for g in groups))
    return [i for i in range(F.shape[1]) if i not in drop]


def train_components(j):
    rows, models, synthetic = D.rows(GENERATOR_SHARE[j]), {}, {}
    cen, nb = anchor(rows, j), len(S.BANK)

    def add(name, spec, rows=rows, seeds=(0,)):
        models[name] = fit(spec, rows, TREES_SMALL, seeds)
        synthetic[name] = dict(rmse=rmse(spec.predict(F[te], E[te]) - Y[te, j]), examples=int(len(rows)))

    add("reference model", ModelSpec("reference", j, cen))
    if len(D.train) > len(rows):
        add("all generator-based examples", ModelSpec("all", j, anchor(D.train, j)), D.train)
    cf = rows[D.closed_form[rows]]
    add("closed-form populations only", ModelSpec("closed-form", j, anchor(cf, j)), cf)
    add("no anchor", ModelSpec("no anchor", j, None, use_anchor=False))
    add(
        "no classical estimators",
        ModelSpec(
            "no estimators",
            j,
            None,
            without("classical estimates", "subsampling curve", "mean and moment-method indicator"),
            use_anchor=False,
        ),
    )
    k = [i for i in range(nb) if S.BANK[i] != "Kong-Valiant"]
    add(
        "no Kong-Valiant",
        ModelSpec(
            "no Kong-Valiant",
            j,
            anchor(rows, j, k),
            without("mean and moment-method indicator", drop=estimate_columns([nb - 1])),
            k,
        ),
    )
    k = [i for i in range(nb) if S.BANK[i] not in ("Half-sample jackknife", "Richardson extrapolation")]
    add(
        "no subsampling curve",
        ModelSpec("no curve", j, anchor(rows, j, k), without("subsampling curve", drop=estimate_columns([5, 6])), k),
    )
    add("no marginal statistics", ModelSpec("no marginals", j, cen, without("marginal statistics")))
    add("no quantiles and shares", ModelSpec("no quantiles", j, cen, without("eigenvalue quantiles", "leading shares")))
    held_out = {}
    for group, kinds in S.FAMILY_GROUPS.items():
        a, b = rows[~np.isin(D.kind[rows], kinds)], te[np.isin(D.kind[te], kinds)]
        add("without " + group, ModelSpec(group, j, anchor(a, j)), a)
        held_out[group] = dict(
            examples=len(b),
            held_out=rmse(models["without " + group].predict(F[b], E[b]) - Y[b, j]),
            in_prior=rmse(models["reference model"].predict(F[b], E[b]) - Y[b, j]),
        )
    rng = np.random.default_rng(1)
    for m in [m for m in (1000, 2000, 4000, 8000, 16000) if m < len(rows)]:
        a = np.sort(rng.choice(rows, m, replace=False))
        add(f"{m} training examples", ModelSpec("size", j, anchor(a, j)), a)
    for s in range(5):
        add(
            f"subset {s}",
            ModelSpec("subset", j, cen),
            np.sort(rng.choice(rows, int(0.8 * len(rows)), replace=False)),
            (100 + s,),
        )
    # a multilayer perceptron in place of the trees
    from sklearn.neural_network import MLPRegressor

    spec = ModelSpec("MLP", j, cen)
    X, m = spec.design(F[rows], E[rows])
    spec.scaler = (X.mean(0), X.std(0) + 1e-9)
    spec.models = [
        MLPRegressor(hidden_layer_sizes=(256, 256), early_stopping=True, max_iter=300, random_state=0, alpha=1e-4).fit(
            (X - spec.scaler[0]) / spec.scaler[1], Y[rows, j] - m
        )
    ]
    models["MLP in place of the trees"] = spec
    synthetic["MLP in place of the trees"] = dict(
        rmse=rmse(spec.predict(F[te], E[te]) - Y[te, j]), examples=int(len(rows))
    )
    for name, r in synthetic.items():
        print(f"{name:40s} synthetic RMSE {r['rmse']:.3f}")
    pickle.dump(models, open(f"{MOD}/components_{j}.pkl", "wb"))
    json.dump(dict(synthetic=synthetic, held_out=held_out), open(f"{MOD}/components_{j}.json", "w"), indent=1)


if task == "components":
    train_components(int(sys.argv[2]))
else:
    train_main()
