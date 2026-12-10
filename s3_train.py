"""Stage 3: fit Spec-PFN (LightGBM correction to a robust classical anchor), split-conformal intervals and the ablations.
usage: python s3_train.py main main      -> centred model, both functionals, 3 bags + conformal
       python s3_train.py main ablate    -> ablations on log effective rank
       python s3_train.py vendi main     -> uncentred / unit-norm (Vendi) model, log effective rank only
Split by generated batch (populations never straddle batches): last 3 batches = synthetic test, 2 before = calibration."""
import os, sys, glob, time, pickle, json
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from lightgbm import LGBMRegressor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import specpfn_lib as S
from specpfn_model import ModelSpec, GROUPS, NB, bank_cols

mode, stage = sys.argv[1], sys.argv[2]
W = os.environ.get("SPEC_WORKDIR", "work")
GEN, MOD = os.environ.get("SPEC_GEN", W + "/prior"), os.environ.get("SPEC_MOD", W + "/models")
os.makedirs(MOD, exist_ok=True)
t0 = time.time()
files = sorted(glob.glob(f"{GEN}/{mode}_*.npz"))
Z = [np.load(f) for f in files]
F = np.vstack([z["F"] for z in Z]); E = np.vstack([z["E"] for z in Z]); Y = np.vstack([z["Y"] for z in Z])
kind = np.concatenate([z["kind"] for z in Z]); nn = np.concatenate([z["n"] for z in Z]); pp = np.concatenate([z["p"] for z in Z])
batch = np.concatenate([np.full(len(z["Y"]), i) for i, z in enumerate(Z)])
nbt = len(files)
test = batch >= nbt - 3
cal = (batch >= nbt - 5) & ~test
train = ~(test | cal)
train_all = train.copy()                              # every generated training task (all prior components)


def prior_rows(share):
    """training mask keeping all closed-form tasks and a random subset of finite-population tasks with the given share."""
    cf_ = np.where(train_all & np.isin(kind, S.CF_KINDS))[0]
    fp_ = np.where(train_all & ~np.isin(kind, S.CF_KINDS))[0]
    k_ = int(round(share / (1 - share) * len(cf_))) if share < 0.99 else len(fp_)
    keep_fp = np.random.default_rng(12345).choice(fp_, min(k_, len(fp_)), replace=False)
    m_ = np.zeros(len(Y), bool); m_[cf_] = True; m_[keep_fp] = True
    return m_


# share of finite-population tasks per functional, chosen on the dev populations (s3c_prior_mixture.py); "a,b" = (log erank, log d90)
TRAIN_J = {0: train_all, 1: train_all}
if os.environ.get("SPEC_FP_SHARE") and mode == "main":
    for j_, sh in enumerate(map(float, os.environ["SPEC_FP_SHARE"].split(","))):
        TRAIN_J[j_] = prior_rows(sh) if sh < 0.45 else train_all
        print(f"prior for {S.FUN[j_]}: finite-population share {sh:.2f} -> {TRAIN_J[j_].sum()} training tasks", flush=True)
train = TRAIN_J[0]
print(f"{mode}: {len(Y)} tasks from {nbt} batches; train {train.sum()} cal {cal.sum()} test {test.sum()}", flush=True)
MAIN = dict(n_estimators=2500, learning_rate=0.02, num_leaves=63, min_child_samples=30, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, n_jobs=1)
AB = dict(MAIN, n_estimators=1000, learning_rate=0.05)
if os.environ.get("SPEC_DEBUG"):                      # pipeline check only: tiny models
    MAIN = dict(MAIN, n_estimators=60, learning_rate=0.2)
    AB = dict(AB, n_estimators=40, learning_rate=0.2)


def centre(rows, j, keep=range(NB)):
    keep = list(keep)
    r = np.sqrt(((E[rows][:, keep, j] - Y[rows, j][:, None]) ** 2).mean(0))
    return [keep[i] for i in np.argsort(r)[:3]]


def fit(spec, rows, params, seeds=(0,)):
    X, m = spec.design(F[rows], E[rows])
    yt = Y[rows, spec.j] - m
    spec.models = [LGBMRegressor(**dict(params, random_state=s)).fit(X, yt) for s in seeds]
    return spec


def keep_except(*groups, extra_drop=()):
    drop = set(extra_drop)
    for g in groups:
        drop |= set(GROUPS[g].tolist())
    return [i for i in range(F.shape[1]) if i not in drop]


funcs_to_fit = [0, 1] if mode == "main" else [0]
if stage == "main":
    out = {}
    for j in funcs_to_fit:
        train = TRAIN_J[j]
        cen = centre(train, j)
        print(f"functional {S.FUN[j]}: anchor = median of {[S.BANK[k] for k in cen]} ({train.sum()} training tasks)", flush=True)
        spec = fit(ModelSpec("Spec-PFN", j, None, cen), np.where(train)[0], MAIN, seeds=(0, 1, 2))
        print(f"   fitted 3 bags {time.time() - t0:.0f}s", flush=True)
        # conformal: out-of-fold residuals -> residual-scale model -> normalised scores on the calibration split
        tr = np.where(train)[0]
        rng = np.random.default_rng(0)
        pops = batch[tr] * 100000 + np.arange(len(tr)) // 4          # folds assigned to consecutive blocks of four training rows
        fold = rng.permutation(3)[0] * 0 + (np.unique(pops, return_inverse=True)[1] % 3)
        roof = np.zeros(len(tr))
        for k in range(3):
            s_ = fit(ModelSpec("oof", j, None, cen), tr[fold != k], AB)
            roof[fold == k] = Y[tr[fold == k], j] - s_.predict(F[tr[fold == k]], E[tr[fold == k]])
        Xd, _ = spec.design(F[tr], E[tr])
        spec.scale_model = LGBMRegressor(**dict(AB, n_estimators=600, learning_rate=0.03, num_leaves=31)).fit(Xd, np.log(np.abs(roof) + 1e-4))
        ci = np.where(cal)[0]
        Xc, _ = spec.design(F[ci], E[ci])
        score = np.abs(Y[ci, j] - spec.predict(F[ci], E[ci])) / np.exp(spec.scale_model.predict(Xc))
        fpc = ~np.isin(kind[ci], S.CF_KINDS)                        # finite-population calibration tasks
        spec.q_fp = {}
        for lev in (0.5, 0.68, 0.8, 0.9, 0.95):
            k = int(np.ceil((len(score) + 1) * lev))
            spec.q[lev] = float(np.sort(score)[min(k, len(score)) - 1])
            sf = np.sort(score[fpc])
            k = int(np.ceil((len(sf) + 1) * lev))
            spec.q_fp[lev] = float(sf[min(k, len(sf)) - 1])
        print(f"   conformal q90 {spec.q[0.9]:.3f} (finite-population calibration {spec.q_fp[0.9]:.3f}, {fpc.sum()} tasks)  {time.time() - t0:.0f}s", flush=True)
        out[j] = spec
    pickle.dump(out, open(f"{MOD}/{mode}_main.pkl", "wb"))
    # synthetic held-out test predictions
    te = np.where(test)[0]
    res = dict(Y=Y[te], E=E[te], kind=kind[te], n=nn[te], p=pp[te])
    for j, spec in out.items():
        res[f"pred{j}"] = spec.predict(F[te], E[te])
        lo, hi = spec.interval(F[te], E[te], 0.9)
        res[f"lo{j}"], res[f"hi{j}"] = lo, hi
        e = res[f"pred{j}"] - Y[te, j]
        eb = E[te][:, :, j] - Y[te, j][:, None]
        print(f"[synthetic test] {S.FUN[j]}: Spec-PFN RMSE {np.sqrt((e ** 2).mean()):.3f} | best bank "
              f"{S.BANK[np.argmin((eb ** 2).mean(0))]} {np.sqrt((eb ** 2).mean(0)).min():.3f} | 90% coverage {((Y[te, j] >= lo) & (Y[te, j] <= hi)).mean():.3f}", flush=True)
    np.savez(f"{MOD}/{mode}_synthetic_test.npz", **res)

elif stage == "ablate":
    j = 0
    train = TRAIN_J[0]
    tr = np.where(train)[0]
    te = np.where(test)[0]
    cen = centre(train, j)
    specs, syn_rmse = {}, {}

    def add(name, spec, rows=tr, params=AB, seeds=(0,)):
        specs[name] = fit(spec, rows, params, seeds)
        e = specs[name].predict(F[te], E[te]) - Y[te, j]
        syn_rmse[name] = dict(rmse=float(np.sqrt((e ** 2).mean())), n_train=int(len(rows)))
        print(f"  {name:48s} synthetic-test RMSE {np.sqrt((e ** 2).mean()):.4f}  {time.time() - t0:.0f}s", flush=True)

    add("full (ablation settings)", ModelSpec("full", j, None, cen))
    cf = tr[np.isin(kind[tr], S.CF_KINDS)]
    tr_all = np.where(train_all)[0]
    if len(tr_all) > len(tr):
        add("with all representation-generator tasks", ModelSpec("allprior", j, None, centre(train_all, j)), rows=tr_all)
    if len(cf) < len(tr):
        add("closed-form prior only", ModelSpec("cf", j, None, centre(np.isin(np.arange(len(Y)), cf), j)), rows=cf)
    add("no anchor (direct prediction)", ModelSpec("direct", j, None, None, use_anchor=False))
    add("no classical estimators (spectral tokens only)", ModelSpec("pure", j, None, None, feat_keep=keep_except("estimator bank", "learning curve (n/2, n/4)", "mean / KV flag"), use_anchor=False))
    nokv = [k for k in range(NB) if S.BANK[k] != "Kong-Valiant"]
    add("no Kong-Valiant", ModelSpec("nokv", j, None, centre(train, j, nokv), feat_keep=keep_except("mean / KV flag", extra_drop=bank_cols([NB - 1], 0)), bank_keep=nokv))
    nolc = [k for k in range(NB) if S.BANK[k] not in ("Half-sample jackknife", "Richardson extrapolation")]
    add("no subsample learning curve", ModelSpec("nolc", j, None, centre(train, j, nolc), feat_keep=keep_except("learning curve (n/2, n/4)", extra_drop=bank_cols([5, 6], 0)), bank_keep=nolc))
    add("no marginal statistics", ModelSpec("nomarg", j, None, cen, feat_keep=keep_except("marginal statistics")))
    add("no eigenvalue-shape tokens", ModelSpec("noshape", j, None, cen, feat_keep=keep_except("eigen-quantiles", "top-eigenvalue shares")))
    LOKO = {"deep-network features": ["deepnet"], "CNN features": ["conv"], "tabular": ["tabular"], "cluster mixtures": ["cluster"],
            "ReLU features": ["relu"], "linear-transform families": ["gauss", "t5", "elliptical", "sparse"], "binary factor": ["binfactor"]}
    loko_res = {}
    for g, ks in LOKO.items():
        tk = te[np.isin(kind[te], ks)]
        if np.isin(kind[tr], ks).any():
            rows = tr[~np.isin(kind[tr], ks)]
            nm = "leave out " + g
            add(nm, ModelSpec(nm, j, None, centre(np.isin(np.arange(len(Y)), rows), j)), rows=rows)
            e_lo = specs[nm].predict(F[tk], E[tk]) - Y[tk, j]
            e_in = specs["full (ablation settings)"].predict(F[tk], E[tk]) - Y[tk, j]
        else:                                        # family absent from the chosen prior: final model vs a model that saw it
            e_lo = specs["full (ablation settings)"].predict(F[tk], E[tk]) - Y[tk, j]
            e_in = specs["with all representation-generator tasks"].predict(F[tk], E[tk]) - Y[tk, j]
        eb = E[tk][:, :, j] - Y[tk, j][:, None]
        loko_res[g] = dict(n=len(tk), loko=float(np.sqrt((e_lo ** 2).mean())), included=float(np.sqrt((e_in ** 2).mean())),
                           best_bank=float(np.sqrt((eb ** 2).mean(0)).min()), best_bank_name=S.BANK[int(np.argmin((eb ** 2).mean(0)))])
        print("     held-out kind:", g, loko_res[g], flush=True)
    rng = np.random.default_rng(1)
    pops_tr = np.unique(batch[tr] * 100000 + (np.arange(len(tr)) // 4))
    for m_ in [m_ for m_ in (1000, 2000, 4000, 8000, 16000) if m_ < len(tr)]:
        rows = np.sort(rng.choice(tr, m_, replace=False))
        add(f"training tasks {m_}", ModelSpec("size", j, None, centre(np.isin(np.arange(len(Y)), rows), j)), rows=rows)
    for s in range(5):
        rows = np.sort(rng.choice(tr, int(0.8 * len(tr)), replace=False))
        add(f"seed {s}", ModelSpec("seed", j, None, cen), rows=rows, seeds=(100 + s,))
    # neural-network head on the same design (architecture check)
    from sklearn.neural_network import MLPRegressor
    sp = ModelSpec("mlp", j, None, cen)
    X, m = sp.design(F[tr], E[tr])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    sp.scaler = (mu, sd)
    sp.models = [MLPRegressor(hidden_layer_sizes=(256, 256), early_stopping=True, max_iter=300, random_state=0, alpha=1e-4).fit((X - mu) / sd, Y[tr, j] - m)]
    specs["neural-network head (MLP)"] = sp
    e = sp.predict(F[te], E[te]) - Y[te, j]
    syn_rmse["neural-network head (MLP)"] = dict(rmse=float(np.sqrt((e ** 2).mean())), n_train=int(len(tr)))
    print(f"  {'neural-network head (MLP)':48s} synthetic-test RMSE {np.sqrt((e ** 2).mean()):.4f}  {time.time() - t0:.0f}s", flush=True)
    pickle.dump(specs, open(f"{MOD}/{mode}_ablations.pkl", "wb"))
    json.dump(syn_rmse, open(f"{MOD}/{mode}_ablation_synthetic.json", "w"), indent=1)
    json.dump(loko_res, open(f"{MOD}/{mode}_loko_synthetic.json", "w"), indent=1)
print(f"done {time.time() - t0:.0f}s")
