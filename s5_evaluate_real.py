"""Stage 5: apply Spec-PFN (main model, conformal intervals, ablations) to the saved real-sample features and collect
every estimate in one long table: results/real_estimates.csv.gz  (one row per population x n x draw x functional x method)."""
import os, sys, glob, json, pickle, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import specpfn_lib as S

W = os.environ.get("SPEC_WORKDIR", "work")
RF, MOD = W + "/realfeat", os.environ.get("SPEC_MOD", W + "/models")
OUT = os.environ.get("SPEC_OUT", "results")
os.makedirs(OUT, exist_ok=True)
MAN = {}
for f in sorted(glob.glob(W + "/pops/manifest_*.json")):
    MAN.update(json.load(open(f)))
main = pickle.load(open(MOD + "/main_main.pkl", "rb"))
abl = pickle.load(open(MOD + "/main_ablations.pkl", "rb")) if os.path.exists(MOD + "/main_ablations.pkl") else {}
if os.path.exists(MOD + "/main_scaling.pkl"):
    abl.update({"SCL " + k: v for k, v in pickle.load(open(MOD + "/main_scaling.pkl", "rb")).items()})
cfm = pd.read_pickle(W + "/closedform_real.pkl") if os.path.exists(W + "/closedform_real.pkl") else None
LEVELS = (0.5, 0.68, 0.8, 0.9, 0.95)
rows = []
t0 = time.time()
for fn in sorted(glob.glob(RF + "/*.npz")):
    z = np.load(fn, allow_pickle=True)
    name = str(z["name"]); info = MAN[name]
    n, rep, grid = z["n"], z["rep"], z["grid"]
    has = ~np.isnan(z["F"][:, 0])
    F, E = z["F"][has], z["E"][has]
    base = dict(pop=name, set=info["set"], modality=info["modality"], p=int(z["p"]), N=int(z["N"]))
    for j in (0, 1):
        truth = float(z["truth"][j])
        est = {}
        est["Spec-PFN"] = np.full(len(n), np.nan); est["Spec-PFN"][has] = main[j].predict(F, E)
        for lev in LEVELS:
            for cal, suf in (("all", ""), ("fp", "_fp")):
                lo, hi = main[j].interval(F, E, lev, cal)
                est[f"lo{lev}{suf}"] = np.full(len(n), np.nan); est[f"lo{lev}{suf}"][has] = lo
                est[f"hi{lev}{suf}"] = np.full(len(n), np.nan); est[f"hi{lev}{suf}"][has] = hi
        for k, b in enumerate(S.BANK):
            est[b] = np.full(len(n), np.nan); est[b][has] = E[:, k, j]
        est["Plug-in"] = z["plug_any"][:, j]                         # also defined on the large grid
        est["Analytical NLS"] = z["nls_any"][:, j]
        est["Nonlinear shrinkage (official)"] = z["onls"][:, j]
        est["Bootstrap bias correction"] = z["boot"][:, j]
        est["Simulation-based inversion"] = z["siminv"][:, j]
        if j == 0:
            for an, spec in abl.items():
                est["ABL: " + an] = np.full(len(n), np.nan); est["ABL: " + an][has] = spec.predict(F, E)
        D = pd.DataFrame(est)
        D["n"], D["rep"], D["grid"], D["functional"], D["truth"] = n, rep, grid, S.FUN[j], truth
        for k_, v_ in base.items():
            D[k_] = v_
        rows.append(D)
    print("%-55s %.0fs" % (name, time.time() - t0), flush=True)
R = pd.concat(rows, ignore_index=True)
if cfm is not None:
    R = R.merge(cfm, on=["pop", "n", "rep", "functional"], how="left")
    # Spec-PFN = mean of the mixed-prior and the closed-form models; intervals move with the centre
    R["Spec-PFN mixed-prior model"] = R["Spec-PFN"]
    has = R["Spec-PFN closed-form model"].notna()
    ens = np.where(has, (R["Spec-PFN"] + R["Spec-PFN closed-form model"]) / 2, R["Spec-PFN"])
    shift = ens - R["Spec-PFN"]
    for c in [c for c in R.columns if c.startswith("lo0") or c.startswith("hi0")]:
        R[c] = R[c] + shift
    R["Spec-PFN"] = ens
R.to_csv(OUT + "/real_estimates.csv.gz", index=False)
print(R.shape, "saved", time.time() - t0)
