"""Bias on Gaussian populations with p = 256 units and eigenvalues i^-a, for eleven exponents a and twelve sample sizes
with six samples each. Output: results/bias_maps.npz with the estimates of the log effective rank
"""

import pickle

import numpy as np

import closedform_prior as CF
import specpfn_lib as S
from specpfn_model import closed_form_estimate

P, SAMPLES = 256, 6
NS, AS = np.array([20, 28, 40, 57, 80, 113, 160, 226, 320, 453, 640, 905]), np.round(np.linspace(0, 2, 11), 2)
mixed, closed = (pickle.load(open(f"{S.WORK}/models/{m}.pkl", "rb")) for m in ("mixed_prior", "closed_form"))
truth, spec, bank = (
    np.zeros(len(AS)),
    np.zeros((len(AS), len(NS), SAMPLES)),
    np.zeros((len(AS), len(NS), SAMPLES, len(S.BANK))),
)
for i, a in enumerate(AS):
    lam = np.arange(1, P + 1, dtype=float) ** (-a)
    truth[i] = S.funcs(lam)[0]
    for j, n in enumerate(NS):
        for k in range(SAMPLES):
            rng = np.random.default_rng([i, j, k, 5])
            X = rng.standard_normal((n, P)) * np.sqrt(lam)
            F, E = S.estimators_features(X, rng)
            F4, E4 = CF.estimators_features(X, np.random.default_rng([i, j, k, 11]))
            spec[i, j, k] = (mixed[0].predict(F, E)[0] + closed_form_estimate(closed, F4, E4)[0, 0]) / 2
            bank[i, j, k] = E[:, 0]
            bank[i, j, k, S.BANK.index("Nonlinear shrinkage")] = S.nonlinear_shrinkage(X)[0]
np.savez(S.RESULTS + "/bias_maps.npz", p=P, ns=NS, exponents=AS, truth=truth, spec=spec, bank=bank)
