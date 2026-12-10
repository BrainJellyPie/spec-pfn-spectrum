"""Stage 8c: wall-clock time of one Spec-PFN estimate (features, classical estimator bank, both correction models and the
conformal interval, both functionals) on one CPU core, for p = 512 (ResNet-18 final block) and n = 100 and 400."""
import os, sys, json, time, pickle, glob
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import specpfn_lib as S
W = os.environ.get("SPEC_WORKDIR", "work")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cf_tasks as CF
MAN = {}
for f in sorted(glob.glob(W + "/pops/manifest_*.json")):
    MAN.update(json.load(open(f)))
main = pickle.load(open(W + "/models/main_main.pkl", "rb"))
cfm, CENc = pickle.load(open(W + "/models/closedform_model.pkl", "rb"))
X = np.load(W + "/pops/" + MAN["ResNet-18 (ImageNet) CIFAR-10 layer4.1 output"]["file"]).astype(np.float64)
out = {}
for n in (100, 400):
    ts = []
    for rep in range(5):
        r = np.random.default_rng(rep)
        Xs = X[r.choice(len(X), n, replace=False)]
        t = time.perf_counter()
        F, E = S.estimators_features(Xs, r)
        F4, E4 = CF.estimators_features(Xs, r)
        for j in (0, 1):
            a = main[j].predict(F, E)
            main[j].interval(F, E, 0.9)
            m = np.median(E4[CENc[j], j])
            b = cfm[j].predict(np.r_[F4, E4[:, j] - m, m][None, :])
        ts.append(time.perf_counter() - t)
    out[n] = float(np.median(ts))
    print("n", n, "p", X.shape[1], "median seconds", round(out[n], 2), [round(x, 2) for x in ts])
json.dump(out, open("results/timing.json", "w"))
