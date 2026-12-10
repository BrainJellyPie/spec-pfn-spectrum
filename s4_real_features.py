"""Stage 4: draw small samples from each real population and compute the Spec-PFN input features, the classical
estimator bank and the evaluation-only baselines. One .npz per population (lock files let two workers share the list).
Grids:  core  n = 50, 100, 200, 400  x 20 draws : bank + official NLS + bootstrap BC + simulation inversion
        edge  n = 25, 800            x 10 draws : bank + official NLS
        large n = 1600, 3200         x 10 draws : cheap closed-form baselines only (sample-efficiency curves)
usage: python s4_real_features.py   (run with BLAS threads pinned to 1)"""
import os, sys, json, glob, time, zlib
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import specpfn_lib as S

W = os.environ.get("SPEC_WORKDIR", "work")
POP = W + "/pops"
OUT = W + "/realfeat"
os.makedirs(OUT, exist_ok=True)
MAN = {}
for f in sorted(glob.glob(POP + "/manifest_*.json")):
    MAN.update(json.load(open(f)))
names = sorted(MAN)
t0 = time.time()
GRID = [(n, 20, "core") for n in (50, 100, 200, 400)] + [(25, 10, "edge"), (800, 10, "edge")] + [(1600, 10, "large"), (3200, 10, "large")]


def cheap(X):
    ell, Xc, N = S.spectrum(X)
    n, p = X.shape
    plug = S.funcs(ell)
    out = {"Plug-in": plug}
    try:
        out["Analytical NLS"] = S.funcs(np.maximum(S.nls_spectrum(ell, p, N), 1e-12))
    except Exception:
        out["Analytical NLS"] = np.full(2, np.nan)
    return out


for pi, name in enumerate(names):
    fn = OUT + "/" + MAN[name]["file"].replace(".npy", ".npz")
    if os.path.exists(fn) or os.path.exists(fn + ".lock"):
        continue
    open(fn + ".lock", "w").close()
    X = np.load(POP + "/" + MAN[name]["file"]).astype(np.float64)
    N, p = X.shape
    truth = S.funcs(S.pop_truth(X))
    R = dict(n=[], rep=[], grid=[], F=[], E=[], onls=[], boot=[], siminv=[], plug_large=[], nls_large=[])
    for n, reps, g in GRID:
        if n > N // 4:
            continue
        for rep in range(reps):
            rng = np.random.default_rng([zlib.crc32(name.encode()), n, rep, 7])   # stable per population name
            Xs = X[rng.choice(N, n, replace=False)]
            R["n"].append(n); R["rep"].append(rep); R["grid"].append(g)
            if g == "large":
                c = cheap(Xs)
                R["F"].append(None); R["E"].append(None); R["onls"].append(np.full(2, np.nan))
                R["boot"].append(np.full(2, np.nan)); R["siminv"].append(np.full(2, np.nan))
                R["plug_large"].append(c["Plug-in"]); R["nls_large"].append(c["Analytical NLS"])
                continue
            F, E = S.estimators_features(Xs, rng)
            R["F"].append(F); R["E"].append(E)
            try:
                R["onls"].append(S.official_nls(Xs))
            except Exception:
                R["onls"].append(np.full(2, np.nan))
            if g == "core":
                R["boot"].append(S.bootstrap_bc(Xs, rng, B=20))
                R["siminv"].append(S.sim_inversion(Xs, rng))
            else:
                R["boot"].append(np.full(2, np.nan)); R["siminv"].append(np.full(2, np.nan))
            R["plug_large"].append(E[0]); R["nls_large"].append(E[3])
    nf = len(S.feature_groups()) and sum(len(v) for v in S.feature_groups().values())
    Fm = np.array([f if f is not None else np.full(nf, np.nan) for f in R["F"]])
    Em = np.array([e if e is not None else np.full((len(S.BANK), 2), np.nan) for e in R["E"]])
    np.savez(fn, name=name, truth=truth, N=N, p=p, n=np.array(R["n"]), rep=np.array(R["rep"]), grid=np.array(R["grid"]),
             F=Fm, E=Em, onls=np.array(R["onls"]), boot=np.array(R["boot"]), siminv=np.array(R["siminv"]),
             plug_any=np.array(R["plug_large"]), nls_any=np.array(R["nls_large"]))
    os.remove(fn + ".lock")
    print("%-55s p=%4d erank %.1f d90 %.0f  %.0fs" % (name, p, np.exp(truth[0]), np.exp(truth[1]), time.time() - t0), flush=True)
print("done %.0fs" % (time.time() - t0))
