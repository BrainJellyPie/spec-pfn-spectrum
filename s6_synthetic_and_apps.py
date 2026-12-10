"""Stage 6: synthetic phase diagram and the three applications.  usage: python s6_synthetic_and_apps.py PART
  phase    : Gaussian populations with power-law spectra lambda_i = i^-a (p = 256), grid of n and a, 6 draws per cell
  depth    : ResNet-18 (ImageNet) block outputs on CIFAR-10 test images; truth from all 10k images
  dynamics : Fashion-MNIST MLP hidden layers at 10 training checkpoints; truth from 10k held-out images
  vendi    : Vendi score (cosine kernel = unit-norm rows, uncentred) of CIFAR-10 class subsets, ResNet-18 penultimate features
Outputs go to results/*.npz (regenerated figures read only these)."""
import os, sys, pickle, time, json, zlib
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import specpfn_lib as S

part = sys.argv[1]
W = os.environ.get("SPEC_WORKDIR", "work")
MOD, APP = os.environ.get("SPEC_MOD", W + "/models"), W + "/apps"
OUT = os.environ.get("SPEC_OUT", "results")
os.makedirs(OUT, exist_ok=True)
main = pickle.load(open(MOD + "/main_main.pkl", "rb"))
t0 = time.time()
# second correction model: the closed-form model with its own feature code (centred mode only)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cf_tasks as CF
PM, PCEN = pickle.load(open(W + "/models/closedform_model.pkl", "rb"))


def closedform_pred(Xs, rng):
    F4, E4 = CF.estimators_features(Xs, rng)
    out = []
    for j in (0, 1):
        Ej = E4[:, j]
        m = np.median(Ej[PCEN[j]])
        out.append(m + PM[j].predict(np.r_[F4, Ej - m, m][None, :])[0])
    return np.array(out)


def run(X, n, reps, key, center=True, model=None, extra=False):
    """estimates for `reps` draws of n rows: returns (Spec-PFN [reps, 2 or 1], lo90, hi90, bank [reps, 8, 2])."""
    model = model or main
    P, LO, HI, B, OB = [], [], [], [], []
    for rep in range(reps):
        rng = np.random.default_rng([zlib.crc32(key.encode()), n, rep, 3])
        Xs = X[rng.choice(len(X), n, replace=False)]
        F, E = S.estimators_features(Xs, rng, center)
        p5 = np.array([model[j].predict(F, E)[0] for j in sorted(model)])
        iv = [model[j].interval(F, E, 0.9, "all") for j in sorted(model)] + [model[j].interval(F, E, 0.9, "fp") for j in sorted(model)]
        lo_ = np.array([v[0][0] for v in iv]); hi_ = np.array([v[1][0] for v in iv])
        if center and model is main:                 # average of the mixed-prior and the closed-form models
            pe = (p5 + closedform_pred(Xs, np.random.default_rng([zlib.crc32(key.encode()), n, rep, 11]))) / 2
            sh = np.r_[pe - p5, pe - p5]
            lo_, hi_, p5 = lo_ + sh, hi_ + sh, pe
        P.append(p5); LO.append(lo_); HI.append(hi_)     # interval columns: functionals (all-task cal), then (finite-pop cal)
        B.append(E)
        if extra:
            try:
                OB.append(S.official_nls(Xs) if center else np.full(2, np.nan))
            except Exception:                       # nonlinshrink needs n > p
                OB.append(np.full(2, np.nan))
    return np.array(P), np.array(LO), np.array(HI), np.array(B), (np.array(OB) if extra else None)


if part == "phase":
    p, NS, AS, reps = 256, np.array([20, 28, 40, 57, 80, 113, 160, 226, 320, 453, 640, 905]), np.round(np.linspace(0, 2, 11), 2), 6
    T, P, B = np.zeros(len(AS)), np.zeros((len(AS), len(NS), reps)), np.zeros((len(AS), len(NS), reps, len(S.BANK)))
    for ia, a in enumerate(AS):
        lam = np.arange(1, p + 1, dtype=float) ** (-a)
        T[ia] = S.funcs(lam)[0]
        for i_n, n in enumerate(NS):
            for rep in range(reps):
                rng = np.random.default_rng([ia, i_n, rep, 5])
                X = rng.standard_normal((n, p)) * np.sqrt(lam)
                F, E = S.estimators_features(X, rng)
                P[ia, i_n, rep] = (main[0].predict(F, E)[0] + closedform_pred(X, np.random.default_rng([ia, i_n, rep, 11]))[0]) / 2
                B[ia, i_n, rep] = E[:, 0]
        print("a=%.1f done %.0fs" % (a, time.time() - t0), flush=True)
    np.savez(OUT + "/synthetic_phase.npz", p=p, ns=NS, alphas=AS, truth=T, specpfn=P, bank=B, bank_names=np.array(S.BANK))

if part == "depth":
    te = np.load(APP + "/resnet18_cifar10_test.npz")
    LAYERS = ["stem"] + [f"layer{L}.{i}" for L in range(1, 5) for i in range(2)]
    res = {}
    for L in LAYERS:
        X = te[L].astype(np.float64)
        X = X[:, X.std(0) > 0]
        truth = S.funcs(S.pop_truth(X))
        for n in (50, 100, 200):
            P, LO, HI, B, OB = run(X, n, 20, "depth" + L, extra=True)
            res[f"{L}|{n}"] = dict(truth=truth, p=X.shape[1], P=P, LO=LO, HI=HI, B=B, OB=OB)
        print(L, X.shape, np.exp(truth).round(1), "%.0fs" % (time.time() - t0), flush=True)
    pickle.dump(dict(layers=LAYERS, res=res, bank=S.BANK), open(OUT + "/app_depth.pkl", "wb"))

if part == "dynamics":
    d = np.load(APP + "/fashion_mlp_dynamics.npz")
    res = {}
    for lay in ("H1", "H2"):
        for ci, ck in enumerate(d["steps"]):
            X = d[lay][ci].astype(np.float64)
            X = X[:, X.std(0) > 0]
            truth = S.funcs(S.pop_truth(X))
            for n in (50, 100, 200):
                P, LO, HI, B, _ = run(X, n, 20, f"dyn{lay}{ck}")
                res[f"{lay}|{ck}|{n}"] = dict(truth=truth, p=X.shape[1], P=P, LO=LO, HI=HI, B=B)
            print(lay, ck, X.shape, np.exp(truth).round(1), "%.0fs" % (time.time() - t0), flush=True)
    pickle.dump(dict(steps=d["steps"], acc=d["acc"], res=res, bank=S.BANK), open(OUT + "/app_dynamics.pkl", "wb"))

if part == "vendi":
    vmod = pickle.load(open(MOD + "/vendi_main.pkl", "rb"))
    tr = np.load(APP + "/resnet18_cifar10_train.npz")
    X0, y = tr["layer4.1"].astype(np.float64), tr["y"]
    Xn = X0 / np.linalg.norm(X0, axis=1, keepdims=True)
    rng = np.random.default_rng(2026)
    sets = []
    for k in (1, 2, 3, 4, 5, 6, 8, 10):
        for c in range(1 if k == 10 else 4):
            sets.append(tuple(sorted(rng.choice(10, k, replace=False).tolist())))
    res = {}
    for s in sets:
        Xp = Xn[np.isin(y, s)]
        truth = S.funcs(S.pop_truth(Xp, center=False))[0]
        for n in (25, 50, 100, 200, 400):
            P, LO, HI, B, _ = run(Xp, n, 12, "vendi" + str(s), center=False, model=vmod)
            res[(s, n)] = dict(truth=truth, P=P[:, 0], LO=LO[:, 0], HI=HI[:, 0], B=B[:, :, 0])
        print(s, len(Xp), "Vendi %.1f" % np.exp(truth), "%.0fs" % (time.time() - t0), flush=True)
    pickle.dump(dict(sets=sets, res=res, bank=S.BANK), open(OUT + "/app_vendi.pkl", "wb"))
print("done %s %.0fs" % (part, time.time() - t0))
