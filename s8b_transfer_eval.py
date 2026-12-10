"""Stage 8b: apply the trained Spec-PFN models (mixed-prior model with its conformal scale, closed-form model)
to the samples of stage 8 and write one long table per part:
  results/dinov2_estimates.csv.gz   (DINOv2 populations, n = 25..800)
  results/n1600_estimates.csv.gz    (original populations, n = 1,600)
usage: python s8b_transfer_eval.py feat|large"""
import os, sys, glob, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import specpfn_lib as S

W = os.environ.get("SPEC_WORKDIR", "work")
part = sys.argv[1]
RF = W + ("/realfeat_dinov2" if part == "feat" else "/realfeat_n1600")
OUT = "results/" + ("dinov2_estimates.csv.gz" if part == "feat" else "n1600_estimates.csv.gz")
main = pickle.load(open(W + "/models/main_main.pkl", "rb"))
cfm, CENc = pickle.load(open(W + "/models/closedform_model.pkl", "rb"))
LEVELS = (0.5, 0.68, 0.8, 0.9, 0.95)
rows = []
for fn in sorted(glob.glob(RF + "/*.npz")):
    z = np.load(fn, allow_pickle=True)
    F, E, F4, E4 = z["F"], z["E"], z["F4"], z["E4"]
    for j in (0, 1):
        D = pd.DataFrame(dict(pop=str(z["name"]), p=int(z["p"]), N=int(z["N"]), n=z["n"], rep=z["rep"], grid=z["grid"], functional=S.FUN[j], truth=float(z["truth"][j])))
        mix = main[j].predict(F, E)
        m4 = np.median(E4[:, CENc[j], j], axis=1)
        cf = m4 + cfm[j].predict(np.c_[F4, E4[:, :, j] - m4[:, None], m4])
        D["Spec-PFN (mixed-prior model)"] = mix
        D["Spec-PFN (closed-form model)"] = cf
        D["Spec-PFN"] = (mix + cf) / 2
        for lev in LEVELS:
            lo, hi = main[j].interval(F, E, lev)
            D[f"lo{lev}"], D[f"hi{lev}"] = lo + (D["Spec-PFN"] - mix), hi + (D["Spec-PFN"] - mix)
        for k, b in enumerate(S.BANK):
            D[b] = E[:, k, j]
        D["Nonlinear shrinkage"] = np.where(np.isnan(z["onls"][:, j]), E[:, 3, j], z["onls"][:, j])
        D["Bootstrap bias correction"] = z["boot"][:, j]
        D["Simulation-based inversion"] = z["siminv"][:, j]
        rows.append(D)
R = pd.concat(rows, ignore_index=True)
R.to_csv(OUT, index=False)
print(R.shape, "saved", OUT)
