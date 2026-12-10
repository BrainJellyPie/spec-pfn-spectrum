"""Closed-form prior: sampling of population spectra and sizes for the closed-form correction model."""
import numpy as np
import cf_features as S2
from cf_features import funcs, kv_spectrum, FUN, BASE
from cf_spectra import sample_spectrum as _ss

def sample_spectrum(rng, p):
    if rng.random() < 0.15:                                   # near-flat spectra
        lam = np.exp(rng.uniform(0, 0.5) * rng.standard_normal(p)) * np.arange(1, p + 1, dtype=float) ** (-rng.uniform(0, 0.3))
        return np.sort(lam)[::-1] / lam.mean(), "flat"
    return _ss(rng, p)

KINDS = ["gauss", "t5", "elliptical", "sparse", "cluster", "relu", "binfactor"]
def sample_population(rng, p, n, kind=None):
    kind = kind or KINDS[rng.choice(7, p=[.22, .08, .17, .08, .18, .19, .08])]
    if kind == "binfactor":
        k = int(rng.integers(1, 21)); s = np.arange(1, k + 1, dtype=float) ** (-rng.uniform(0, 1.5)); W = rng.standard_normal((p, k)) * np.sqrt(s) * np.exp(rng.uniform(np.log(0.1), np.log(3))) / np.sqrt(k)
        pi = np.exp(rng.uniform(np.log(0.003), np.log(0.5), p)); nb = int(p * rng.uniform(0.2, 1.0)); isb = np.zeros(p, bool); isb[rng.choice(p, nb, replace=False)] = True
        e = np.where(isb, ((rng.random((n, p)) < pi) - pi) / np.sqrt(pi * (1 - pi)), rng.standard_normal((n, p)))
        X = rng.standard_normal((n, k)) @ W.T + e; pop = np.linalg.eigvalsh(W @ W.T + np.eye(p))[::-1]
        return X, pop, kind, "binfactor"
    if kind == "elliptical":
        lam, fam = sample_spectrum(rng, p); sg = rng.uniform(0.05, 1.0); X = rng.standard_normal((n, p)) * np.exp(sg * rng.standard_normal((n, 1)) - sg * sg) * np.sqrt(lam)
        return X, lam, kind, fam
    if kind in ("gauss", "t5", "sparse") and rng.random() < 0.3:
        lam, fam = sample_spectrum(rng, p)
        if kind == "gauss": Z = rng.standard_normal((n, p))
        elif kind == "t5": Z = rng.standard_t(5, (n, p)) / np.sqrt(5 / 3)
        else:
            f = rng.uniform(0.05, 0.5); Z = rng.standard_normal((n, p)) * (rng.random((n, p)) < f) / np.sqrt(f)
        return Z * np.sqrt(lam), lam, kind, fam
    return S2.sample_population(rng, p, n, kind)

def marginal_features(X):
    sd = X.std(0); ok = sd > 0; Z = (X[:, ok] - X[:, ok].mean(0)) / sd[ok]; sk = (Z ** 3).mean(0); ku = (Z ** 4).mean(0)
    return np.array([(X == 0).mean(), (X < 0).mean(), np.median(sk), np.abs(sk).mean(), np.log(np.median(ku)), np.log(np.quantile(ku, 0.9))])

def estimators_features(X, rng):
    F, E = S2.estimators_features(X, rng); return np.r_[F, marginal_features(X)], E

def sample_task(rng, kind=None):
    p = int(np.exp(rng.uniform(np.log(30), np.log(400)))); n = int(np.exp(rng.uniform(np.log(30), np.log(500))))
    X, pop, kind, fam = sample_population(rng, p, n, kind); pop = np.maximum(pop, 1e-14 * pop.max()); F, E = estimators_features(X, rng)
    return F, E, funcs(pop, p), (kind, fam, n, p)

def make_batch(seed, m):
    rng = np.random.default_rng(seed); Fs, Es, Ys, Ms = [], [], [], []
    for _ in range(m):
        F, E, y, M = sample_task(rng); Fs.append(F); Es.append(E); Ys.append(y); Ms.append(M)
    return np.array(Fs), np.array(Es), np.array(Ys), Ms
