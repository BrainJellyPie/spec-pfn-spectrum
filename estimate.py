"""Effective rank and d90 of a representation from a sample, with 90% intervals.
usage: python estimate.py SAMPLE.npy [SECOND.npy]     (items x units; a second sample adds the interval for the ratio of the two)
From Python: from estimate import estimate, ratio. The models of train_models.py, train_closed_form.py and
extended_models.py are read from <work>/models and the estimates on the 32 real populations, which calibrate the
intervals, from results/. Representations with up to 800 units use the original prior, wider ones the extended prior.
"""

import pickle
import sys

import numpy as np

import closedform_prior as CF
import specpfn_lib as S
from evaluation import SP, by_sample, load
from specpfn_model import closed_form_estimate, quantile

_MODELS = {}


def _models(prior):
    """both correction models and the conformal quantiles for one representation and for the ratio of two."""
    if prior not in _MODELS:
        read, extended = lambda name: pickle.load(open(f"{S.WORK}/models/{name}.pkl", "rb")), prior == "extended"
        mixed, closed = read("extended") if extended else (read("mixed_prior"), read("closed_form"))
        q = {}
        for fn, d in load("real", extended=extended).groupby("functional"):
            T = d.groupby("pop").truth.first()
            A, H, t = by_sample(d, SP, T.index), by_sample(d, "hw0.9", T.index), T.values
            i, j = np.triu_indices(len(t), 1)
            pairs = [
                np.abs(A[i, u] - A[j, v] - (t[i] - t[j])[:, None]) / np.hypot(H[i, u], H[j, v])
                for u in range(4)
                for v in range(4)
            ]
            q[fn] = quantile((d.truth - d[SP]).abs() / d["hw0.9"], 0.9), quantile(np.concatenate(pairs).ravel(), 0.9)
        _MODELS[prior] = mixed, closed, q
    return _MODELS[prior]


def estimate(X, prior=None, seed=0):
    """X: items x units.  For each quantity, the estimate, the 90% interval and the plug-in estimate."""
    X = np.asarray(X, np.float64)
    X = X[:, X.std(0) > 0]
    prior = prior or ("original" if X.shape[1] <= 800 else "extended")
    mixed, closed, q = _models(prior)
    F, E = S.estimators_features(X, np.random.default_rng(seed))
    C, out = (
        closed_form_estimate(
            closed, *CF.estimators_features(X, np.random.default_rng(seed + 1)), reciprocal=prior == "extended"
        ),
        {},
    )
    for j, fn in enumerate(S.FUN):
        e, w = (mixed[j].predict(F, E)[0] + C[0, j]) / 2, mixed[j].half_width(F, E, 0.9)[0]
        h = q[fn][0] * w
        out[fn.replace("log ", "")] = dict(
            estimate=float(np.exp(e)),
            interval=(float(np.exp(e - h)), float(np.exp(e + h))),
            plug_in=float(np.exp(E[0, j])),
            log=float(e),
            log_half_width=float(q[fn][1] * w),
        )
    return out


def ratio(A, B):
    """ratio of two dimensionalities with its 90% interval, from two results of estimate()."""
    out = {}
    for k in A:
        d, h = A[k]["log"] - B[k]["log"], np.hypot(A[k]["log_half_width"], B[k]["log_half_width"])
        out[k] = dict(ratio=float(np.exp(d)), interval=(float(np.exp(d - h)), float(np.exp(d + h))))
    return out


if __name__ == "__main__":
    R = [estimate(np.load(f)) for f in sys.argv[1:3]]
    for f, r in zip(sys.argv[1:3], R):
        for k, v in r.items():
            print(
                f"{f}  {k}: {v['estimate']:.1f}  90% interval {v['interval'][0]:.1f} to {v['interval'][1]:.1f}  (plug-in {v['plug_in']:.1f})"
            )
    if len(R) == 2:
        for k, v in ratio(*R).items():
            print(f"ratio of {k}: {v['ratio']:.2f}  90% interval {v['interval'][0]:.2f} to {v['interval'][1]:.2f}")
