"""Stage 10: nonlinear shrinkage as a comparison method, with the kernel Hilbert transform evaluated in a numerically
stable form (specpfn_lib.nls_spectrum_stable), and simulation-based inversion started from this spectrum. Samples are
regenerated from the random streams of stages 4, 6 and 8, so they match the samples of those stages exactly.
The estimator bank of Spec-PFN evaluates the published formulas directly.
usage: python s10_nonlinear_shrinkage.py PART [K WK]
  real      : 32 populations, core / edge / large grids (simulation-based inversion on the core grid)
  dinov2    : DINOv2 populations (core / edge, with simulation-based inversion) and the n = 1,600 grid
  apps      : phase grid, depth profile, training dynamics and Vendi samples
  synthetic : held-out synthetic test batches, regenerated with the same random numbers as stage 1
  merge     : add these values to the result files read by s7 and s9"""
import os, sys, json, glob, time, zlib, pickle
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import specpfn_lib as S

part = sys.argv[1]
K, WK = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (1, 0)
W = os.environ.get("SPEC_WORKDIR", "work")
OUT = W + "/nls_stable"
RES = os.environ.get("SPEC_OUT", "results")
os.makedirs(OUT, exist_ok=True)
t0 = time.time()


def start_changes(ell, p, N):
    """True if the stable and the direct evaluation give different start spectra for simulation-based inversion."""
    try:
        a = np.sort(np.maximum(S.nls_spectrum(ell, p, N), 1e-12))
    except Exception:
        return True
    b = np.sort(np.maximum(S.nls_spectrum_stable(ell, p, N), 1e-12))
    return len(a) != len(b) or not np.all(np.isfinite(a)) or np.max(np.abs(a - b) / b) > 1e-8


def redo_population(name, X, grids, out_fn, sbi_grid="core"):
    N, p = X.shape
    R = dict(n=[], rep=[], grid=[], nls=[], nls_direct=[], plug=[], sbi=[], boot=[], changed=[])
    for n, reps, g in grids:
        if n > N // 4:
            continue
        for rep in range(reps):
            rng = np.random.default_rng([zlib.crc32(name.encode()), n, rep, 7])
            Xs = X[rng.choice(N, n, replace=False)]
            ell, _, Nn = S.spectrum(Xs)
            R["n"].append(n); R["rep"].append(rep); R["grid"].append(g)
            R["plug"].append(S.funcs(ell))
            R["nls"].append(S.nls_stable(Xs))
            try:
                R["nls_direct"].append(S.funcs(np.maximum(S.nls_spectrum(ell, p, Nn), 1e-12)))
            except Exception:
                R["nls_direct"].append(np.full(2, np.nan))
            ch = g == sbi_grid and start_changes(ell, p, Nn)
            R["changed"].append(ch)
            if ch:                                      # follow the random stream of stage 4 up to the inversion
                S.estimators_features(Xs, rng)
                R["boot"].append(S.bootstrap_bc(Xs, rng, B=20))
                R["sbi"].append(S.sim_inversion(Xs, rng))
            else:
                R["boot"].append(np.full(2, np.nan)); R["sbi"].append(np.full(2, np.nan))
    np.savez(out_fn, name=name, **{k: np.array(v) for k, v in R.items()})
    return int(np.sum(R["changed"])), len(R["n"])


if part in ("real", "dinov2"):
    jobs = []
    if part == "real":
        MAN = {}
        for f in sorted(glob.glob(W + "/pops/manifest_*.json")):
            MAN.update(json.load(open(f)))
        G = [(n, 20, "core") for n in (50, 100, 200, 400)] + [(25, 10, "edge"), (800, 10, "edge")] + [(1600, 10, "large"), (3200, 10, "large")]
        jobs = [(nm, W + "/pops/" + MAN[nm]["file"], G, f"{OUT}/real_{MAN[nm]['file'].replace('.npy', '.npz')}") for nm in sorted(MAN)]
    else:
        MR = json.load(open(W + "/pops_dinov2/manifest_dinov2.json"))
        G = [(n, 20, "core") for n in (50, 100, 200, 400)] + [(25, 10, "edge"), (800, 10, "edge")]
        jobs = [(nm, W + "/pops_dinov2/" + MR[nm]["file"], G, f"{OUT}/dinov2_{MR[nm]['file'].replace('.npy', '.npz')}") for nm in sorted(MR)]
        MAN = {}
        for f in sorted(glob.glob(W + "/pops/manifest_*.json")):
            MAN.update(json.load(open(f)))
        jobs += [(nm, W + "/pops/" + MAN[nm]["file"], [(1600, 10, "xl")], f"{OUT}/n1600_{MAN[nm]['file'].replace('.npy', '.npz')}") for nm in sorted(MAN)]
    for i, (nm, path, G, fn) in enumerate(jobs):
        if i % K != WK or os.path.exists(fn):
            continue
        X = np.load(path).astype(np.float64)
        ch, tot = redo_population(nm, X, G, fn)
        print(f"{nm[:50]:50s} {ch:4d} of {tot:4d} inversions recomputed  {time.time() - t0:.0f}s", flush=True)

if part == "apps":
    APP = W + "/apps"
    res = {}
    p, NS, AS, reps = 256, np.array([20, 28, 40, 57, 80, 113, 160, 226, 320, 453, 640, 905]), np.round(np.linspace(0, 2, 11), 2), 6
    ph = np.zeros((len(AS), len(NS), reps, 2))
    for ia, a in enumerate(AS):
        lam = np.arange(1, p + 1, dtype=float) ** (-a)
        for i_n, n in enumerate(NS):
            for rep in range(reps):
                rng = np.random.default_rng([ia, i_n, rep, 5])
                ph[ia, i_n, rep] = S.nls_stable(rng.standard_normal((n, p)) * np.sqrt(lam))
    res["phase"] = ph
    print("phase", f"{time.time() - t0:.0f}s", flush=True)

    def draws(X, n, reps, key, center=True):
        out = []
        for rep in range(reps):
            rng = np.random.default_rng([zlib.crc32(key.encode()), n, rep, 3])
            out.append(S.nls_stable(X[rng.choice(len(X), n, replace=False)], center))
        return np.array(out)

    te = np.load(APP + "/resnet18_cifar10_test.npz")
    for L in ["stem"] + [f"layer{L}.{i}" for L in range(1, 5) for i in range(2)]:
        X = te[L].astype(np.float64)
        X = X[:, X.std(0) > 0]
        for n in (50, 100, 200):
            res[f"depth|{L}|{n}"] = draws(X, n, 20, "depth" + L)
    print("depth", f"{time.time() - t0:.0f}s", flush=True)
    d = np.load(APP + "/fashion_mlp_dynamics.npz")
    for lay in ("H1", "H2"):
        for ci, ck in enumerate(d["steps"]):
            X = d[lay][ci].astype(np.float64)
            X = X[:, X.std(0) > 0]
            for n in (50, 100, 200):
                res[f"dyn|{lay}|{ck}|{n}"] = draws(X, n, 20, f"dyn{lay}{ck}")
    print("dynamics", f"{time.time() - t0:.0f}s", flush=True)
    tr = np.load(APP + "/resnet18_cifar10_train.npz")
    X0, y = tr["layer4.1"].astype(np.float64), tr["y"]
    Xn = X0 / np.linalg.norm(X0, axis=1, keepdims=True)
    rng = np.random.default_rng(2026)
    sets = []
    for k in (1, 2, 3, 4, 5, 6, 8, 10):
        for c in range(1 if k == 10 else 4):
            sets.append(tuple(sorted(rng.choice(10, k, replace=False).tolist())))
    for s in sets:
        Xp = Xn[np.isin(y, s)]
        for n in (25, 50, 100, 200, 400):
            res[f"vendi|{s}|{n}"] = draws(Xp, n, 12, "vendi" + str(s), center=False)[:, 0]
    print("vendi", f"{time.time() - t0:.0f}s", flush=True)
    pickle.dump(res, open(f"{OUT}/apps.pkl", "wb"))

if part == "synthetic":
    REC = []

    def stub(X, rng, center=True):
        """consumes the random numbers of S.estimators_features (two permutations) and records plug-in and stable NLS."""
        n, p = X.shape
        ell, _, N = S.spectrum(X, center)
        for _ in range(2):
            rng.permutation(n)
        plug = S.funcs(ell)
        try:
            nl = S.funcs(np.maximum(S.nls_spectrum_stable(ell, p, N), 1e-12))
        except Exception:
            nl = plug.copy()
        REC.append(np.vstack([plug, nl]))
        return np.zeros(1), np.vstack([plug, nl])

    S.estimators_features = stub
    files = sorted(glob.glob(W + "/prior/main_*.npz"))
    seeds = [int(os.path.basename(f)[5:9]) for f in files][-3:]
    for i, seed in enumerate(seeds):
        fn = f"{OUT}/synthetic_{seed:04d}.npz"
        if i % K != WK or os.path.exists(fn):
            continue
        REC.clear()
        S.make_tasks(500000 + seed, 1000, center=True, vendi=False, tasks_per_pop=4)
        A = np.array(REC)[:1000]
        np.savez(fn, plug=A[:, 0], nls=A[:, 1])
        print(f"synthetic seed {seed} {time.time() - t0:.0f}s", flush=True)

if part == "merge":
    import pandas as pd
    # real populations: core / edge / large
    rows = []
    for f in sorted(glob.glob(f"{OUT}/real_*.npz")):
        z = np.load(f, allow_pickle=True)
        for j, fn_ in enumerate(S.FUN):
            rows.append(pd.DataFrame(dict(pop=str(z["name"]), n=z["n"], rep=z["rep"], functional=fn_, nls_stable=z["nls"][:, j],
                                          plug_check=z["plug"][:, j], sbi_new=z["sbi"][:, j], boot_check=z["boot"][:, j])))
    Q = pd.concat(rows, ignore_index=True)
    R = pd.read_csv(RES + "/real_estimates.csv.gz")
    if "Simulation-based inversion (direct start)" not in R:
        R["Simulation-based inversion (direct start)"] = R["Simulation-based inversion"]
    R = R.drop(columns=[c for c in ("Nonlinear shrinkage (stable)",) if c in R]).merge(Q, on=["pop", "n", "rep", "functional"], how="left")
    assert np.allclose(R["plug_check"], R["Plug-in"], atol=1e-9), "regenerated samples differ"
    ok = R["boot_check"].notna()
    assert np.allclose(R.loc[ok, "boot_check"], R.loc[ok, "Bootstrap bias correction"], atol=1e-9), "random stream differs"
    R["Nonlinear shrinkage (stable)"] = R["nls_stable"]
    R["Simulation-based inversion"] = np.where(R["sbi_new"].notna(), R["sbi_new"], R["Simulation-based inversion (direct start)"])
    R = R.drop(columns=["nls_stable", "plug_check", "sbi_new", "boot_check"])
    R.to_csv(RES + "/real_estimates.csv.gz", index=False)
    print("real:", int(ok.sum()), "inversions recomputed;", R.shape)
    # DINOv2 and n = 1,600
    for tag, csv in (("dinov2", "dinov2_estimates.csv.gz"), ("n1600", "n1600_estimates.csv.gz")):
        rows = []
        for f in sorted(glob.glob(f"{OUT}/{tag}_*.npz")):
            z = np.load(f, allow_pickle=True)
            if len(z["n"]) == 0:                        # population smaller than 4 x 1,600 items
                continue
            for j, fn_ in enumerate(S.FUN):
                rows.append(pd.DataFrame(dict(pop=str(z["name"]), n=z["n"], rep=z["rep"], functional=fn_, nls_stable=z["nls"][:, j],
                                              plug_check=z["plug"][:, j], sbi_new=z["sbi"][:, j], boot_check=z["boot"][:, j])))
        Q = pd.concat(rows, ignore_index=True)
        D = pd.read_csv(RES + "/" + csv)
        if "Nonlinear shrinkage (public or direct)" not in D:
            D["Nonlinear shrinkage (public or direct)"] = D["Nonlinear shrinkage"]
            D["Simulation-based inversion (direct start)"] = D["Simulation-based inversion"]
        D = D.merge(Q, on=["pop", "n", "rep", "functional"], how="left")
        assert np.allclose(D["plug_check"], D["Plug-in"], atol=1e-9), tag
        ok = D["boot_check"].notna()
        assert np.allclose(D.loc[ok, "boot_check"], D.loc[ok, "Bootstrap bias correction"], atol=1e-9), tag
        D["Nonlinear shrinkage"] = D["nls_stable"]
        D["Simulation-based inversion"] = np.where(D["sbi_new"].notna(), D["sbi_new"], D["Simulation-based inversion (direct start)"])
        D.drop(columns=["nls_stable", "plug_check", "sbi_new", "boot_check"]).to_csv(RES + "/" + csv, index=False)
        print(tag, int(ok.sum()), "inversions recomputed")
    # synthetic test batches
    A = [np.load(f) for f in sorted(glob.glob(f"{OUT}/synthetic_*.npz"))]
    Z = np.load(W + "/models/main_synthetic_test.npz", allow_pickle=True)
    plug = np.vstack([a["plug"] for a in A]); nls = np.vstack([a["nls"] for a in A])
    assert np.allclose(plug, Z["E"][:, 0, :], atol=1e-9), "synthetic samples differ"
    np.savez(RES + "/synthetic_test_nls_stable.npz", nls=nls)
    os.system(f"cp {OUT}/apps.pkl {RES}/apps_nls_stable.pkl")
    print("merge done")
print("done", part, f"{time.time() - t0:.0f}s")
