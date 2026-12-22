"""Depth profile, training dynamics and diversity of image sets.
usage: python applications.py features    random samples, inputs of the models and classical estimates -> <work>/features/applications.npz
       python applications.py estimates   -> results/applications_estimates.csv.gz
  depth       stem and residual blocks of ResNet-18, 10,000 CIFAR-10 test images; 20 samples of 50, 100 and 200 images
  dynamics    two hidden layers of an MLP at ten training steps, 10,000 held-out Fashion-MNIST images; 20 samples of 50, 100 and 200 images
  vendi       Vendi score of 29 sets of CIFAR-10 training images from 1 to 10 classes; 12 samples of 25 to 400 images
  generated   Vendi score of ten sets of DCGAN images with different scales of the latent vectors; 12 samples of 25 to 400 images
Depth profile and training dynamics use the models with the extended prior, the Vendi scores the Vendi model.
"""

import pickle
import sys

import numpy as np
import pandas as pd

import closedform_prior as CF
import specpfn_lib as S
from specpfn_model import closed_form_estimate

BLOCKS = ["stem"] + [f"layer{l}.{i}" for l in range(1, 5) for i in range(2)]
unit = lambda X: X / np.linalg.norm(X, axis=1, keepdims=True)


def populations():
    """(application, state, name of the random stream, items) for every population."""
    test, mlp, train, gen = (
        np.load(f"{S.WORK}/apps/{f}.npz")
        for f in ("resnet18_cifar10_test", "fashion_mlp_dynamics", "resnet18_cifar10_train", "dcgan_features")
    )
    for b in BLOCKS:
        yield "depth", b, "depth" + b, test[b]
    for layer in ("H1", "H2"):
        for i, step in enumerate(mlp["steps"]):
            yield "dynamics", f"{layer}|{step}", f"dyn{layer}{step}", mlp[layer][i]
    X, y, rng = unit(train["layer4.1"].astype(np.float64)), train["y"], np.random.default_rng(2026)
    for classes in (1, 2, 3, 4, 5, 6, 8, 10):
        for _ in range(1 if classes == 10 else 4):
            s = tuple(sorted(rng.choice(10, classes, replace=False).tolist()))
            yield "vendi", "-".join(map(str, s)), "vendi" + str(s), X[np.isin(y, s)]
    for s in (k for k in gen.files if k.startswith("s")):
        yield "generated", s, "gan" + s, unit(gen[s].astype(np.float64))


def features():
    rows = []
    for app, state, name, X in populations():
        X, center = X.astype(np.float64), app in ("depth", "dynamics")
        X = X[:, X.std(0) > 0] if center else X
        truth = S.funcs(S.pop_truth(X, center))
        for n in (50, 100, 200) if center else (25, 50, 100, 200, 400):
            for k in range(20 if center else 12):
                rng = S.stream(name, n, k, 3)
                Xs = X[rng.choice(len(X), n, replace=False)]
                F, E = S.estimators_features(Xs, rng, center)
                F4, E4 = (
                    CF.estimators_features(Xs, S.stream(name, n, k, 11))
                    if center
                    else (np.full(72, np.nan), np.full((8, 3), np.nan))
                )
                if app != "generated":
                    rng = S.stream(name, n, k, 3)
                    rng.choice(len(X), n, replace=False)
                rows.append(
                    dict(
                        app=app,
                        state=state,
                        p=X.shape[1],
                        n=n,
                        rep=k,
                        truth=truth,
                        F=F,
                        E=E,
                        F4=F4,
                        E4=E4,
                        nls=S.nonlinear_shrinkage(Xs, center),
                        boot=S.bootstrap_bc(Xs, rng, center=center),
                        inversion=S.sim_inversion(Xs, rng, center=center),
                    )
                )
        print(app, state, "population value %.1f" % np.exp(truth[0]), flush=True)
    np.savez(S.WORK + "/features/applications.npz", **{key: np.array([r[key] for r in rows]) for key in rows[0]})


def estimates():
    z = np.load(S.WORK + "/features/applications.npz")
    center, tables = np.isin(z["app"], ("depth", "dynamics")), []
    (mixed, closed), vendi = (pickle.load(open(f"{S.WORK}/models/{m}.pkl", "rb")) for m in ("extended", "vendi"))
    for j, fn in enumerate(S.FUN):
        for k, model in ((center, mixed[j]),) + (((~center, vendi[0]),) if j == 0 else ()):
            F, E = z["F"][k], z["E"][k]
            a = model.predict(F, E)
            if model is not vendi[0]:
                a = (a + closed_form_estimate(closed, z["F4"][k], z["E4"][k], reciprocal=True)[:, j]) / 2
            D = pd.DataFrame(
                {
                    **{key: z[key][k] for key in ("app", "state", "p", "n", "rep")},
                    "functional": fn,
                    "truth": z["truth"][k, j],
                    "Spec-PFN": a,
                    **{b: E[:, q, j] for q, b in enumerate(S.BANK)},
                }
            )
            D["Nonlinear shrinkage"], D["Bootstrap bias correction"], D["Simulation-based inversion"] = (
                z[key][k, j] for key in ("nls", "boot", "inversion")
            )
            D["Reciprocal extrapolation"] = S.reciprocal(D["Plug-in"], D["Half-sample jackknife"], D["p"])
            tables.append(D)
    D = pd.concat(tables, ignore_index=True)
    D.to_csv(S.RESULTS + "/applications_estimates.csv.gz", index=False)
    for app, d in D[D.functional == S.FUN[0]].groupby("app"):
        print(
            app, "RMSE", {m: round(float(np.sqrt(((d[m] - d.truth) ** 2).mean())), 3) for m in ("Spec-PFN", "Plug-in")}
        )


if __name__ == "__main__":
    {"features": features, "estimates": estimates}[sys.argv[1]]()
