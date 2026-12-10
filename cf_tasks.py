"""Closed-form prior tasks for the closed-form correction model: features, estimator bank including the Kong-Valiant
moment-matching spectrum, and task batches."""
import numpy as np
import cf_features as S2, cf_prior as S3
from cf_features import funcs, kv_spectrum, FUN

BASE = S2.BASE + ["Kong-Valiant"]

def estimators_features(X, rng):
    F, E = S3.estimators_features(X, rng); p = X.shape[1]
    try:
        kv = kv_spectrum(X); kvf = funcs(np.maximum(kv, 1e-12), p) if kv is not None else None
    except Exception:
        kvf = None
    ok = kvf is not None and np.all(np.isfinite(kvf))
    if not ok: kvf = E[-1].copy()                                    # fall back to Richardson
    E4 = np.vstack([E, kvf]); F4 = np.r_[F, kvf, float(ok)]
    return np.where(np.isfinite(F4), F4, 0.0), E4

def sample_task(rng, kind=None):
    p = int(np.exp(rng.uniform(np.log(30), np.log(400)))); n = int(np.exp(rng.uniform(np.log(30), np.log(500))))
    X, pop, kind, fam = S3.sample_population(rng, p, n, kind); pop = np.maximum(pop, 1e-14 * pop.max()); F, E = estimators_features(X, rng)
    return F, E, funcs(pop, p), (kind, fam, n, p)

def make_batch(seed, m):
    rng = np.random.default_rng(seed); Fs, Es, Ys, Ms = [], [], [], []
    for _ in range(m):
        F, E, y, M = sample_task(rng); Fs.append(F); Es.append(E); Ys.append(y); Ms.append(M)
    return np.array(Fs), np.array(Es), np.array(Ys), Ms
