"""Time for the estimates of both quantities with their intervals, for 512 units and samples of 100 and 400 items (median
of five samples). Output: results/run_time.json
"""

import pickle
import time

import numpy as np

import closedform_prior as CF
import specpfn_lib as S
from evaluation import save
from specpfn_model import closed_form_estimate

mixed, closed = (pickle.load(open(f"{S.WORK}/models/{m}.pkl", "rb")) for m in ("mixed_prior", "closed_form"))
X = np.load(f"{S.WORK}/pops/{S.manifest()['ResNet-18 (ImageNet) CIFAR-10 layer4.1 output']['file']}").astype(np.float64)
OUT = {}
for n in (100, 400):
    seconds = []
    for k in range(5):
        rng = np.random.default_rng(k)
        Xs = X[rng.choice(len(X), n, replace=False)]
        t = time.perf_counter()
        F, E = S.estimators_features(Xs, rng)
        closed_form_estimate(closed, *CF.estimators_features(Xs, rng))
        for j in (0, 1):
            mixed[j].interval(F, E, 0.9)
        seconds.append(time.perf_counter() - t)
    OUT[n] = float(np.median(seconds))
print(OUT)
save("run_time", OUT)
