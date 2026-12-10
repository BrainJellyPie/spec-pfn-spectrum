"""Stage 5b: the closed-form correction model (closedform_model.pkl) on exactly the same real samples as stage 4
(core and edge grids). It is the second of the two correction models averaged by Spec-PFN.
Uses the closed-form feature code (cf_spectra, cf_features, cf_prior, cf_tasks)."""
import os, sys, glob, json, pickle, time, zlib
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np, pandas as pd
W = os.environ.get("SPEC_WORKDIR", "work")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cf_tasks as CF
MAN = {}
for f in sorted(glob.glob(W + "/pops/manifest_*.json")):
    MAN.update(json.load(open(f)))
names = sorted(MAN)
models, CEN = pickle.load(open(W + "/models/closedform_model.pkl", "rb"))
FUN = ["log effective rank", "log d90"]
rec = []
t0 = time.time()
for pi, name in enumerate(names):
    X = np.load(W + "/pops/" + MAN[name]["file"]).astype(np.float64)
    N = len(X)
    for n, reps in ((50, 20), (100, 20), (200, 20), (400, 20), (25, 10), (800, 10)):   # core and edge grids of stage 4
        if n > N // 4:
            continue
        for rep in range(reps):
            rng = np.random.default_rng([zlib.crc32(name.encode()), n, rep, 7])   # identical draw to stage 4
            Xs = X[rng.choice(N, n, replace=False)]
            F, E = CF.estimators_features(Xs, np.random.default_rng([zlib.crc32(name.encode()), n, rep, 11]))
            for j in (0, 1):
                Ej = E[:, j]
                m = np.median(Ej[CEN[j]])
                pred = m + models[j].predict(np.r_[F, Ej - m, m][None, :])[0]
                rec.append(dict(pop=name, n=n, rep=rep, functional=FUN[j], **{"Spec-PFN closed-form model": pred}))
    print("%-55s %.0fs" % (name, time.time() - t0), flush=True)
pd.DataFrame(rec).to_pickle(W + "/closedform_real.pkl")
print("done", time.time() - t0)
