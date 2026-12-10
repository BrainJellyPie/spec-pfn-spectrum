"""Stage 7: metrics behind every figure, written to results/figure_data.json (figures are regenerated from it)
and results/paper_tables.txt (numbers quoted in the text)."""
import os, sys, json, pickle, glob
import numpy as np, pandas as pd
from scipy.stats import kendalltau, spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import specpfn_lib as S

W = os.environ.get("SPEC_WORKDIR", "work")
OUT = os.environ.get("SPEC_OUT", "results")
MOD = os.environ.get("SPEC_MOD", W + "/models")
R = pd.read_csv(OUT + "/real_estimates.csv.gz")
# baseline nonlinear shrinkage = stable evaluation of the published formulas (s10); agreement with the public nonlinshrink
# software on every sample it accepts (it rejects samples with an eigenvalue share below 1e-8)
both = R["Nonlinear shrinkage (official)"].notna() & R["Nonlinear shrinkage (stable)"].notna()
dif = (R.loc[both, "Nonlinear shrinkage (official)"] - R.loc[both, "Nonlinear shrinkage (stable)"]).abs()
AGREE = dict(n=int(both.sum()), max_abs=float(dif.max()), median_abs=float(dif.median()), q99_abs=float(dif.quantile(0.99)),
             share_official_core=float(R.loc[R.grid.isin(["core", "edge"]), "Nonlinear shrinkage (official)"].notna().mean()),
             n_rejected=int((R.grid.isin(["core", "edge"]) & R["Nonlinear shrinkage (official)"].isna()).sum()),
             n_core_edge=int(R.grid.isin(["core", "edge"]).sum()))
R["Nonlinear shrinkage"] = R["Nonlinear shrinkage (stable)"]
NLS_K = S.BANK.index("Analytical NLS")
APPS_NLS = pickle.load(open(OUT + "/apps_nls_stable.pkl", "rb")) if os.path.exists(OUT + "/apps_nls_stable.pkl") else None
BASE = ["Plug-in", "Ledoit-Wolf", "OAS", "Nonlinear shrinkage", "Cross-validated PCA",
        "Half-sample jackknife", "Richardson extrapolation", "Kong-Valiant", "Bootstrap bias correction", "Simulation-based inversion"]
METH = ["Spec-PFN"] + BASE
FUN = S.FUN
rng = np.random.default_rng(0)
FD, TXT = {}, []


def rmse(e):
    return float(np.sqrt(np.nanmean(np.square(e))))


def pr(s):
    TXT.append(s)
    print(s)


core = R[R.grid == "core"].copy()
pops = sorted(core["pop"].unique())
info = core.groupby("pop")[["set", "modality", "p", "N"]].first()
FD["nls_agreement"] = AGREE
pr(f"Stable NLS vs public nonlinshrink where the software accepts the sample ({AGREE['n']} estimates): median |diff| {AGREE['median_abs']:.2e}, "
   f"99th percentile {AGREE['q99_abs']:.2e}, max {AGREE['max_abs']:.2e}; software rejects {AGREE['n_rejected']} of {AGREE['n_core_edge']} core/edge samples")
FD["pops"] = {p_: dict(set=info.loc[p_, "set"], modality=info.loc[p_, "modality"], p=int(info.loc[p_, "p"]), N=int(info.loc[p_, "N"])) for p_ in pops}
FD["real"] = {}
for fn in FUN:
    C = core[core.functional == fn]
    E = C[METH].sub(C["truth"], axis=0)
    d = {}
    for st in ("all", "dev", "new"):
        m = np.ones(len(C), bool) if st == "all" else (C["set"] == st).to_numpy()
        d[f"rmse_{st}"] = {k: rmse(E.loc[m, k]) for k in METH}
        d[f"bias_{st}"] = {k: float(E.loc[m, k].mean()) for k in METH}
        ab = E.loc[m, METH].abs()
        d[f"rank_{st}"] = {k: float(v) for k, v in ab.rank(axis=1).mean().items()}
    ref = min(BASE, key=lambda k: d["rmse_all"][k])
    d["ref_baseline"] = ref
    d["rmse_by_n"] = {k: {int(n): rmse(E.loc[C.n == n, k]) for n in sorted(C.n.unique())} for k in METH}
    per = E.pow(2).groupby(C["pop"]).mean().pow(0.5)
    d["per_pop_rmse"] = {p_: {k: float(per.loc[p_, k]) for k in METH} for p_ in pops}
    best = per[BASE].idxmin(axis=1)
    d["per_pop_best_baseline"] = best.to_dict()
    d["wins"] = int((per["Spec-PFN"] <= per[BASE].min(axis=1)).sum())
    # per-population ratio to the population's own best baseline (oracle choice), bootstrap over draws
    ratio = {}
    for p_ in pops:
        Ep = E[C["pop"] == p_]
        b = best[p_]
        r0 = rmse(Ep["Spec-PFN"]) / rmse(Ep[b])
        bs = []
        idx = np.arange(len(Ep))
        for _ in range(1000):
            s_ = rng.choice(idx, len(idx))
            bs.append(rmse(Ep["Spec-PFN"].to_numpy()[s_]) / rmse(Ep[b].to_numpy()[s_]))
        ratio[p_] = dict(ratio=r0, lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)), best=b,
                         ratio_ref=rmse(Ep["Spec-PFN"]) / rmse(Ep[ref]))
    d["per_pop_ratio"] = ratio
    # population-cluster bootstrap of the pooled RMSE ratio vs the strongest classical estimator
    for st in ("all", "dev", "new"):
        pp = [p_ for p_ in pops if st == "all" or FD["pops"][p_]["set"] == st]
        sq = E.pow(2).groupby(C["pop"]).mean().loc[pp]
        r0 = np.sqrt(sq["Spec-PFN"].mean() / sq[ref].mean())
        bs = [np.sqrt(sq.iloc[s_]["Spec-PFN"].mean() / sq.iloc[s_][ref].mean()) for s_ in (rng.integers(0, len(pp), len(pp)) for _ in range(4000))]
        d[f"ratio_vs_ref_{st}"] = [float(r0), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
    FD["real"][fn] = d
    pr(f"\n[{fn}] real populations, core grid (n=50-400, 20 draws): reference baseline = {ref}")
    for st in ("all", "dev", "new"):
        top = sorted(METH, key=lambda k: d[f'rmse_{st}'][k])[:5]
        pr(f"  {st:4s} RMSE " + ", ".join(f"{k} {d[f'rmse_{st}'][k]:.3f}" for k in top) + f" | ratio vs {ref} {d[f'ratio_vs_ref_{st}'][0]:.2f} [{d[f'ratio_vs_ref_{st}'][1]:.2f}-{d[f'ratio_vs_ref_{st}'][2]:.2f}]")
        pr(f"       mean rank Spec-PFN {d[f'rank_{st}']['Spec-PFN']:.2f} vs best baseline rank {min(d[f'rank_{st}'][k] for k in BASE):.2f}")
    pr(f"  Spec-PFN best on {d['wins']} / {len(pops)} populations; by n: " + ", ".join(f"n={n}: {d['rmse_by_n']['Spec-PFN'][n]:.3f} vs {min(d['rmse_by_n'][k][n] for k in BASE):.3f}" for n in d["rmse_by_n"]["Spec-PFN"]))

# ------------------------------------------------------------------ example curves and sample efficiency (log effective rank)
A = R[R.functional == FUN[0]]
EX = {}
for p_ in pops:
    Ap = A[A["pop"] == p_]
    cur = {}
    for k in ["Spec-PFN", "Plug-in", "Nonlinear shrinkage", "Kong-Valiant", "Richardson extrapolation", "Ledoit-Wolf", "OAS",
              "Cross-validated PCA", "Half-sample jackknife"]:
        g = Ap.groupby("n")[k]
        cur[k] = {int(n): [float(v.mean()), float(v.std()), rmse(v - Ap.loc[v.index, "truth"])] for n, v in g if v.notna().sum() > 0}
    EX[p_] = dict(truth=float(Ap["truth"].iloc[0]), curves=cur)
FD["curves"] = EX
SAV = {}
for p_ in pops:
    cu = EX[p_]["curves"]
    out = {}
    for n0 in (50, 100, 200):
        if n0 not in cu["Spec-PFN"]:
            continue
        target = cu["Spec-PFN"][n0][2]
        o = {}
        for k in ["Plug-in", "Nonlinear shrinkage", "Kong-Valiant", "Richardson extrapolation", "Ledoit-Wolf"]:
            ns = np.array(sorted(cu[k]))
            rs = np.array([cu[k][n][2] for n in ns])
            hit = np.where(rs <= target)[0]
            if len(hit) == 0:
                o[k] = [float(ns.max()), True]          # censored: not reached within the largest n tried
            elif hit[0] == 0:
                o[k] = [float(ns[0]), False]
            else:
                i1 = hit[0]; i0 = i1 - 1               # log-log interpolation between the bracketing sizes
                t = (np.log(rs[i0]) - np.log(target)) / (np.log(rs[i0]) - np.log(rs[i1]))
                o[k] = [float(np.exp(np.log(ns[i0]) + t * (np.log(ns[i1]) - np.log(ns[i0])))), False]
        out[n0] = o
    SAV[p_] = out
FD["sample_efficiency"] = SAV
f100 = [SAV[p_][100]["Plug-in"][0] / 100 for p_ in pops if 100 in SAV[p_]]
cen = sum(SAV[p_][100]["Plug-in"][1] for p_ in pops if 100 in SAV[p_])
pr(f"\nSample efficiency at n=100 (log effective rank): plug-in needs a median {np.median(f100):.1f}x more samples "
   f"(IQR {np.quantile(f100, .25):.1f}-{np.quantile(f100, .75):.1f}; {cen} populations not reached by n=3200 and counted at 3200)")
for k in ["Nonlinear shrinkage", "Kong-Valiant", "Richardson extrapolation", "Ledoit-Wolf"]:
    f_ = [SAV[p_][100][k][0] / 100 for p_ in pops if 100 in SAV[p_]]
    c_ = sum(SAV[p_][100][k][1] for p_ in pops if 100 in SAV[p_])
    pr(f"   {k}: median {np.median(f_):.1f}x ({c_} censored at the largest n tried)")

# ------------------------------------------------------------------ ablations, closed-form model, conformal coverage
C0 = core[core.functional == FUN[0]]
abl_cols = [c for c in C0.columns if c.startswith("ABL: ") and not c.startswith("ABL: SCL ")] + (["Spec-PFN closed-form model"] if "Spec-PFN closed-form model" in C0.columns else [])
FD["ablation_real"] = {c.replace("ABL: ", ""): {st: rmse((C0[c] - C0.truth)[(C0["set"] == st) | (st == "all")]) for st in ("all", "dev", "new")} for c in abl_cols + ["Spec-PFN"]}
if "Spec-PFN closed-form model" in core.columns:
    C1 = core[core.functional == FUN[1]]
    FD["closedform_d90"] = {st: rmse((C1["Spec-PFN closed-form model"] - C1.truth)[(C1["set"] == st) | (st == "all")]) for st in ("all", "dev", "new")}
    FD["final_d90"] = {st: rmse((C1["Spec-PFN"] - C1.truth)[(C1["set"] == st) | (st == "all")]) for st in ("all", "dev", "new")}
    pr(f"Closed-form model, log d90 RMSE (all / dev / new): {FD['closedform_d90']['all']:.3f} / {FD['closedform_d90']['dev']:.3f} / {FD['closedform_d90']['new']:.3f}; final {FD['final_d90']['all']:.3f} / {FD['final_d90']['dev']:.3f} / {FD['final_d90']['new']:.3f}")
if "Spec-PFN mixed-prior model" in core.columns:
    MEM = {}
    for fn in FUN:
        Cf = core[core.functional == fn]
        MEM[fn] = {st: {k: rmse((Cf[c] - Cf.truth)[(Cf["set"] == st) | (st == "all")]) for k, c in
                        (("closed-form model", "Spec-PFN closed-form model"), ("mixed-prior model", "Spec-PFN mixed-prior model"), ("ensemble", "Spec-PFN"),
                         ("best baseline", FD["real"][fn]["ref_baseline"]))} for st in ("all", "dev", "new")}
        pr(f"Ensemble members ({fn}) RMSE all/dev/new: " + "; ".join(f"{k} " + "/".join(f"{MEM[fn][st][k]:.3f}" for st in ("all", "dev", "new")) for k in MEM[fn]["all"]))
    FD["members"] = MEM
pr("\nAblations, real populations, log effective rank RMSE (all / dev / new):")
for k, v in sorted(FD["ablation_real"].items(), key=lambda kv: kv[1]["all"]):
    pr(f"   {k:50s} {v['all']:.3f} / {v['dev']:.3f} / {v['new']:.3f}")
COVS = {}
for suf in ("", "_fp"):
    COV = {}
    for fn in FUN:
        C = core[core.functional == fn]
        COV[fn] = {}
        for lev in (0.5, 0.68, 0.8, 0.9, 0.95):
            inside = (C[f"lo{lev}{suf}"] <= C.truth) & (C.truth <= C[f"hi{lev}{suf}"])
            COV[fn][str(lev)] = {st: float(inside[(C["set"] == st) | (st == "all")].mean()) for st in ("all", "dev", "new")}
            COV[fn][str(lev)]["width"] = float((C[f"hi{lev}{suf}"] - C[f"lo{lev}{suf}"]).median())
            COV[fn][str(lev)]["per_pop"] = inside.groupby(C["pop"]).mean().to_dict()
        pr(f"Conformal coverage [{'all calibration tasks' if suf == '' else 'finite-population calibration'}] ({fn}), nominal 90%: all {COV[fn]['0.9']['all']:.3f}, dev {COV[fn]['0.9']['dev']:.3f}, new {COV[fn]['0.9']['new']:.3f}; median width {COV[fn]['0.9']['width']:.3f}")
    COVS[suf or "_all"] = COV
# calibration variant chosen on the dev populations only: the one whose mean |coverage - nominal| over levels and functionals is smaller
dev_gap = {k: np.mean([abs(v[fn][str(l)]["dev"] - l) for fn in FUN for l in (0.5, 0.68, 0.8, 0.9, 0.95)]) for k, v in COVS.items()}
CHOSEN = min(dev_gap, key=dev_gap.get)
FD["coverage"] = COVS[CHOSEN]
FD["coverage_all_variants"] = COVS
FD["coverage_choice"] = dict(chosen=CHOSEN, dev_gap=dev_gap)
pr(f"Calibration variant chosen on dev populations: {CHOSEN} (mean |coverage - nominal| on dev: {dev_gap})")
# two-stage calibration: keep the synthetic residual-scale model, re-estimate the conformal quantile on one set of real
# populations (truth known) and test coverage on the other set. scale s(x) is proportional to the 90% half-width.
suf = "" if CHOSEN == "_all" else "_fp"
TWO = {}
for fn in FUN:
    C = core[core.functional == fn]
    w = (C[f"hi0.9{suf}"] - C[f"lo0.9{suf}"]) / 2
    sc = (C["Spec-PFN"] - C.truth).abs() / w
    TWO[fn] = {}
    for cal_set, test_set in (("dev", "new"), ("new", "dev")):
        s_cal = np.sort(sc[C["set"] == cal_set].to_numpy())
        out = {}
        for lev in (0.5, 0.68, 0.8, 0.9, 0.95):
            k = int(np.ceil((len(s_cal) + 1) * lev))
            q = s_cal[min(k, len(s_cal)) - 1]
            m = (C["set"] == test_set).to_numpy()
            out[str(lev)] = dict(coverage=float((sc[m] <= q).mean()), width=float((2 * q * w[m]).median()), factor=float(q))
        TWO[fn][f"{cal_set}->{test_set}"] = out
    pr(f"Two-stage calibration ({fn}), nominal 90%: calibrated on dev, tested on new {TWO[fn]['dev->new']['0.9']['coverage']:.3f} "
       f"(width {TWO[fn]['dev->new']['0.9']['width']:.3f}); calibrated on new, tested on dev {TWO[fn]['new->dev']['0.9']['coverage']:.3f}")
FD["coverage_two_stage"] = TWO

# ------------------------------------------------------------------ synthetic held-out test, LOKO, scaling
Z = np.load(MOD + "/main_synthetic_test.npz", allow_pickle=True)
Y, E, kind, nn, pp = Z["Y"], Z["E"].copy(), Z["kind"], Z["n"], Z["p"]
if os.path.exists(OUT + "/synthetic_test_nls_stable.npz"):     # baseline nonlinear shrinkage, stable evaluation
    E[:, NLS_K, :] = np.load(OUT + "/synthetic_test_nls_stable.npz")["nls"]
syn = {}
for j, fn in enumerate(FUN):
    e = Z[f"pred{j}"] - Y[:, j]
    eb = E[:, :, j] - Y[:, j][:, None]
    syn[fn] = dict(overall={"Spec-PFN": rmse(e), **{b: rmse(eb[:, k]) for k, b in enumerate(S.BANK)}},
                   coverage90=float(((Z[f"lo{j}"] <= Y[:, j]) & (Y[:, j] <= Z[f"hi{j}"])).mean()))
    kinds = sorted(set(kind))
    syn[fn]["by_kind"] = {kd: {"Spec-PFN": rmse(e[kind == kd]), **{b: rmse(eb[kind == kd, k]) for k, b in enumerate(S.BANK)}, "n": int((kind == kd).sum())} for kd in kinds}
    ratio = np.log(pp / nn)
    edges = np.array([-np.inf, -1.5, -0.5, 0.5, 1.5, np.inf])
    syn[fn]["by_pn"] = {}
    for a, b_ in zip(edges[:-1], edges[1:]):
        m = (ratio >= a) & (ratio < b_)
        syn[fn]["by_pn"][f"{a}|{b_}"] = {"Spec-PFN": rmse(e[m]), **{b: rmse(eb[m, k]) for k, b in enumerate(S.BANK)}, "n": int(m.sum()), "mid": float(np.median(ratio[m]))}
    best = min(S.BANK, key=lambda b: syn[fn]["overall"][b])
    pr(f"\n[synthetic held-out, {fn}] Spec-PFN {syn[fn]['overall']['Spec-PFN']:.3f} vs best classical {best} {syn[fn]['overall'][best]:.3f}; 90% coverage {syn[fn]['coverage90']:.3f}")
FD["synthetic"] = syn
if os.path.exists(MOD + "/main_loko_synthetic.json"):
    FD["loko"] = json.load(open(MOD + "/main_loko_synthetic.json"))
    LOKO = {"deep-network features": ["deepnet"], "CNN features": ["conv"], "tabular": ["tabular"], "cluster mixtures": ["cluster"],
            "ReLU features": ["relu"], "linear-transform families": ["gauss", "t5", "elliptical", "sparse"], "binary factor": ["binfactor"]}
    for g, v in FD["loko"].items():                                # best classical with the stable nonlinear shrinkage
        m = np.isin(kind, LOKO[g])
        r_ = np.sqrt(((E[m][:, :, 0] - Y[m, 0][:, None]) ** 2).mean(0))
        v["best_bank"], v["best_bank_name"] = float(r_.min()), S.BANK[int(np.argmin(r_))]
    pr("Leave-one-kind-out (synthetic, log erank): " + "; ".join(f"{g}: {v['loko']:.3f} (in prior {v['included']:.3f}, best classical {v['best_bank']:.3f})" for g, v in FD["loko"].items()))
if os.path.exists(MOD + "/main_ablation_synthetic.json"):
    AS = json.load(open(MOD + "/main_ablation_synthetic.json"))
    FD["ablation_synthetic"] = AS
    seeds = [k for k in AS if k.startswith("seed")]
    SC = dict(seed_tasks=AS[seeds[0]]["n_train"], seed_synthetic=[AS[k]["rmse"] for k in seeds],
              seed_real=[FD["ablation_real"][k]["all"] for k in seeds])
    if os.path.exists(MOD + "/main_scaling_synthetic.json"):
        SS = json.load(open(MOD + "/main_scaling_synthetic.json"))
        sizes = sorted({v["tasks"] for v in SS.values()})
        syn_ = [[SS[k]["rmse"] for k in SS if SS[k]["tasks"] == m_] for m_ in sizes]
        real_ = [[rmse((C0["ABL: SCL " + k] - C0.truth)) for k in SS if SS[k]["tasks"] == m_] for m_ in sizes]
        SC.update(tasks=sizes, synthetic=[float(np.mean(v)) for v in syn_], synthetic_sd=[float(np.std(v)) for v in syn_],
                  real=[float(np.mean(v)) for v in real_], real_sd=[float(np.std(v)) for v in real_])
        pr("Training-set size, 3 subsets each (tasks: synthetic / real RMSE, mean): " + ", ".join(f"{t}: {a:.3f} / {b:.3f}" for t, a, b in zip(sizes, SC["synthetic"], SC["real"])))
    FD["scaling"] = SC
    pr(f"Five re-trainings on random 80% subsets: real RMSE {np.mean(SC['seed_real']):.3f} +- {np.std(SC['seed_real']):.3f}; synthetic {np.mean(SC['seed_synthetic']):.4f} +- {np.std(SC['seed_synthetic']):.4f}")
FD["phase"] = None
if os.path.exists(OUT + "/synthetic_phase.npz"):
    P = np.load(OUT + "/synthetic_phase.npz", allow_pickle=True)
    T = P["truth"][:, None, None]
    PB = P["bank"].copy()
    if APPS_NLS is not None:
        PB[..., NLS_K] = APPS_NLS["phase"][..., 0]
    bias_spec = (P["specpfn"] - T).mean(-1)
    bias_bank = (PB - T[..., None]).mean(2)
    rm_bank = np.sqrt(((PB - T[..., None]) ** 2).mean((0, 1, 2)))
    kbest = int(np.argmin(rm_bank))
    FD["phase"] = dict(ns=P["ns"].tolist(), alphas=P["alphas"].tolist(), p=int(P["p"]), truth=P["truth"].tolist(),
                       bias={"Spec-PFN": bias_spec.tolist(), "Plug-in": bias_bank[..., 0].tolist(), S.BANK[kbest]: bias_bank[..., kbest].tolist()},
                       rmse={"Spec-PFN": float(np.sqrt(((P["specpfn"] - T) ** 2).mean())), **{b: float(rm_bank[k]) for k, b in enumerate(S.BANK)}},
                       best_classical=S.BANK[kbest])
    pr(f"Phase grid (Gaussian, p=256): RMSE Spec-PFN {FD['phase']['rmse']['Spec-PFN']:.3f}, best classical {S.BANK[kbest]} {rm_bank[kbest]:.3f}, plug-in {rm_bank[0]:.3f}")

# ------------------------------------------------------------------ applications
if os.path.exists(OUT + "/app_depth.pkl"):
    D = pickle.load(open(OUT + "/app_depth.pkl", "rb"))
    dep = {}
    for L in D["layers"]:
        for n in (50, 100, 200):
            r = D["res"][f"{L}|{n}"]
            if APPS_NLS is not None:
                r["B"] = r["B"].copy(); r["B"][:, NLS_K, :] = APPS_NLS[f"depth|{L}|{n}"]
            dep[f"{L}|{n}"] = dict(truth=r["truth"].tolist(), p=r["p"], spec=r["P"].tolist(), lo=r["LO"].tolist(), hi=r["HI"].tolist(),
                                   bank=r["B"].tolist(), onls=r["OB"].tolist())
    FD["depth"] = dict(layers=D["layers"], res=dep)
    for n in (100,):
        e_s = [np.mean(np.array(dep[f"{L}|{n}"]["spec"])[:, 0]) - dep[f"{L}|{n}"]["truth"][0] for L in D["layers"]]
        e_p = [np.mean(np.array(dep[f"{L}|{n}"]["bank"])[:, 0, 0]) - dep[f"{L}|{n}"]["truth"][0] for L in D["layers"]]
        e_k = [np.mean(np.array(dep[f"{L}|{n}"]["bank"])[:, 7, 0]) - dep[f"{L}|{n}"]["truth"][0] for L in D["layers"]]
        pr(f"\nResNet-18 depth profile, n={n}: mean |bias| of log erank: Spec-PFN {np.mean(np.abs(e_s)):.3f}, plug-in {np.mean(np.abs(e_p)):.3f}, Kong-Valiant {np.mean(np.abs(e_k)):.3f}")
if os.path.exists(OUT + "/app_dynamics.pkl"):
    D = pickle.load(open(OUT + "/app_dynamics.pkl", "rb"))
    steps = [int(s) for s in D["steps"]]
    if APPS_NLS is not None:
        for k_, r in D["res"].items():
            lay_, ck_, n_ = k_.split("|")
            r["B"] = r["B"].copy(); r["B"][:, NLS_K, :] = APPS_NLS[f"dyn|{lay_}|{ck_}|{n_}"]
    dyn = dict(steps=steps, acc=[float(a) for a in D["acc"]], res={}, tau={})
    for lay in ("H1", "H2"):
        for n in (50, 100, 200):
            T_ = np.array([D["res"][f"{lay}|{ck}|{n}"]["truth"][0] for ck in steps])
            Ps = np.array([D["res"][f"{lay}|{ck}|{n}"]["P"][:, 0] for ck in steps])      # ck x reps
            Bs = np.array([D["res"][f"{lay}|{ck}|{n}"]["B"][:, :, 0] for ck in steps])   # ck x reps x bank
            LOs = np.array([D["res"][f"{lay}|{ck}|{n}"]["LO"][:, 0] for ck in steps])
            HIs = np.array([D["res"][f"{lay}|{ck}|{n}"]["HI"][:, 0] for ck in steps])
            dyn["res"][f"{lay}|{n}"] = dict(truth=T_.tolist(), spec=Ps.tolist(), bank=Bs.tolist(), lo=LOs.tolist(), hi=HIs.tolist())
            tau = {"Spec-PFN": [kendalltau(T_, Ps[:, r]).statistic for r in range(Ps.shape[1])]}
            for k, b in enumerate(S.BANK):
                tau[b] = [kendalltau(T_, Bs[:, r, k]).statistic for r in range(Bs.shape[1])]
            dyn["tau"][f"{lay}|{n}"] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in tau.items()}
    # pooled over both layers (20 states): plug-in bias differs between layers, so cross-layer comparisons can flip
    dyn["tau_pooled"], dyn["rmse"] = {}, {}
    for n in (50, 100, 200):
        T_ = np.concatenate([dyn["res"][f"{lay}|{n}"]["truth"] for lay in ("H1", "H2")])
        Ps = np.vstack([np.array(dyn["res"][f"{lay}|{n}"]["spec"]) for lay in ("H1", "H2")])
        Bs = np.vstack([np.array(dyn["res"][f"{lay}|{n}"]["bank"]) for lay in ("H1", "H2")])
        tp = {"Spec-PFN": [kendalltau(T_, Ps[:, r]).statistic for r in range(Ps.shape[1])]}
        rmse_ = {"Spec-PFN": rmse(Ps - T_[:, None])}
        for k, b in enumerate(S.BANK):
            tp[b] = [kendalltau(T_, Bs[:, r, k]).statistic for r in range(Bs.shape[1])]
            rmse_[b] = rmse(Bs[:, :, k] - T_[:, None])
        dyn["tau_pooled"][str(n)] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in tp.items()}
        dyn["rmse"][str(n)] = rmse_
    t_ = dyn["tau_pooled"]["100"]
    pr("Training dynamics, both layers pooled (20 states), n=100: Kendall tau Spec-PFN %.2f, plug-in %.2f, Kong-Valiant %.2f; RMSE Spec-PFN %.3f, plug-in %.3f, Kong-Valiant %.3f"
       % (t_["Spec-PFN"][0], t_["Plug-in"][0], t_["Kong-Valiant"][0], dyn["rmse"]["100"]["Spec-PFN"], dyn["rmse"]["100"]["Plug-in"], dyn["rmse"]["100"]["Kong-Valiant"]))
    FD["dynamics"] = dyn
    for lay in ("H1", "H2"):
        t_ = dyn["tau"][f"{lay}|100"]
        pr(f"Training dynamics {lay}, n=100: Kendall tau with true ordering: Spec-PFN {t_['Spec-PFN'][0]:.2f}, plug-in {t_['Plug-in'][0]:.2f}, best classical {max((v[0], k) for k, v in t_.items() if k != 'Spec-PFN')}")
if os.path.exists(OUT + "/app_vendi.pkl"):
    D = pickle.load(open(OUT + "/app_vendi.pkl", "rb"))
    ven = dict(sets=[list(s) for s in D["sets"]], res={})
    if APPS_NLS is not None:
        for (s, n), r in D["res"].items():
            r["B"] = r["B"].copy(); r["B"][:, NLS_K] = APPS_NLS[f"vendi|{s}|{n}"]
    for (s, n), r in D["res"].items():
        ven["res"][f"{'-'.join(map(str, s))}|{n}"] = dict(truth=float(r["truth"]), spec=r["P"].tolist(), lo=r["LO"].tolist(), hi=r["HI"].tolist(), bank=r["B"].tolist())
    # pairwise ordering under unequal sample sizes: each set gets an independent random n; does the estimate order the pair correctly?
    rs = np.random.default_rng(5)
    keys = [tuple(s) for s in D["sets"]]
    NS = (25, 50, 100, 200, 400)
    acc = {"Spec-PFN": [], "Plug-in": [], "Kong-Valiant": [], "Richardson extrapolation": [], "Analytical NLS": [], "Ledoit-Wolf": []}
    accs = {k: [] for k in acc}
    for _ in range(20000):
        a, b = rs.choice(len(keys), 2, replace=False)
        na, nb = rs.choice(NS), rs.choice(NS)
        ra, rb = D["res"][(keys[a], na)], D["res"][(keys[b], nb)]
        if abs(ra["truth"] - rb["truth"]) < 0.05:
            continue
        ia, ib = rs.integers(12), rs.integers(12)
        sgn = np.sign(ra["truth"] - rb["truth"])
        for k in acc:
            va = ra["P"][ia] if k == "Spec-PFN" else ra["B"][ia, S.BANK.index(k)]
            vb = rb["P"][ib] if k == "Spec-PFN" else rb["B"][ib, S.BANK.index(k)]
            (acc[k] if na != nb else accs[k]).append(np.sign(va - vb) == sgn)
    ven["pair_acc_unequal"] = {k: float(np.mean(v)) for k, v in acc.items()}
    ven["pair_acc_equal"] = {k: float(np.mean(v)) for k, v in accs.items()}
    rm = {"Spec-PFN": [], "Plug-in": [], "Kong-Valiant": [], "Richardson extrapolation": [], "Ledoit-Wolf": [], "Analytical NLS": []}
    for (s, n), r in D["res"].items():
        rm["Spec-PFN"] += list(r["P"] - r["truth"])
        for k in list(rm)[1:]:
            rm[k] += list(r["B"][:, S.BANK.index(k)] - r["truth"])
    ven["rmse"] = {k: rmse(np.array(v)) for k, v in rm.items()}
    FD["vendi"] = ven
    pr(f"Vendi (CIFAR-10 class subsets): RMSE log Vendi " + ", ".join(f"{k} {v:.3f}" for k, v in ven["rmse"].items()) +
       " | pair ordering, unequal n: " + ", ".join(f"{k} {v:.3f}" for k, v in ven["pair_acc_unequal"].items()))
json.dump(FD, open(OUT + "/figure_data.json", "w"))
open(OUT + "/paper_tables.txt", "w").write("\n".join(TXT) + "\n")
print("written figure_data.json")
