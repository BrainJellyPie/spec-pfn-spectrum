"""Closed-form prior: estimator bank and spectral features for the closed-form correction model (three functionals)."""
import numpy as np
from math import comb
from scipy.optimize import linprog
import cf_spectra
from cf_spectra import spectrum, nls_spectrum, sample_spectrum
FUN = ["log effective rank", "log d90", "power-law exponent"]

def alpha_fit(lam, p):
    """minus the least-squares slope of log eigenvalue against log rank over ranks 5%..50% of p (descending spectrum)."""
    lam = np.sort(np.asarray(lam, float))[::-1]; lam = lam[lam > 0]; r = len(lam)
    lo = max(int(np.ceil(0.05 * p)), 3); hi = min(max(int(np.ceil(0.5 * p)), lo + 3), r)
    if hi - lo < 2: lo, hi = 1, r
    if hi - lo < 2: return np.nan
    i = np.arange(lo, hi + 1)
    return float(-np.polyfit(np.log(i), np.log(lam[lo - 1:hi]), 1)[0])

def funcs(lam, p):
    lam = np.asarray(lam, float); lam = lam[lam > 0]; s = lam.sum(); q = lam / s; cs = np.cumsum(np.sort(q)[::-1])
    return np.array([-(q * np.log(q)).sum(), np.log(np.searchsorted(cs, 0.9) + 1.0), alpha_fit(lam, p)])

def atoms_to_spectrum(t, cnt, p):
    o = np.argsort(-t); t = t[o]; c = np.maximum(cnt[o], 0); edges = np.cumsum(c) / c.sum() * p
    k = np.searchsorted(edges, np.arange(p) + 0.5); return t[np.minimum(k, len(t) - 1)]

def kv_spectrum(X, k=6, T=200):
    """Kong & Valiant (2017): unbiased spectral moments from the strictly-upper Gram matrix + L1 moment-matching LP (re-implemented)."""
    Xc = X - X.mean(0); n, p = Xc.shape; A = Xc @ Xc.T; G = np.triu(A, 1); M = np.eye(n); al = []
    for i in range(1, k + 1):
        al.append(np.trace(M @ A) / (p * comb(n, i))); M = M @ G
    al = np.array(al); sc = al[0]; a = al / sc ** np.arange(1, k + 1)
    ell = np.linalg.svd(Xc, compute_uv=False) ** 2 / (n - 1) / sc; xmax = max(ell.max(), 2.0)
    x = np.exp(np.linspace(np.log(1e-3), np.log(xmax), T)); V = np.array([x ** i for i in range(1, k + 1)]); w = 1.0 / (np.abs(a) + 1e-9)
    Aub = np.vstack([np.c_[V, -np.eye(k)], np.c_[-V, -np.eye(k)]]); bub = np.r_[a, -a]
    r = linprog(np.r_[np.zeros(T), w], A_ub=Aub, b_ub=bub, A_eq=np.r_[np.ones(T), np.zeros(k)][None, :], b_eq=[1.0], bounds=[(0, None)] * (T + k), method="highs")
    if r.status != 0: return None
    return atoms_to_spectrum(x, r.x[:T], p)

KINDS = ["gauss", "t5", "elliptical", "sparse", "cluster", "relu"]
def sample_population(rng, p, n, kind=None):
    """returns data X (n x p) and the exact population covariance eigenvalues."""
    kind = kind or KINDS[rng.choice(6, p=[.25, .1, .15, .1, .2, .2])]
    lam, fam = sample_spectrum(rng, p)
    if kind == "cluster":
        C = int(rng.integers(2, 31)); pi = rng.dirichlet(np.ones(C) * rng.uniform(0.3, 3)); lamb, _ = sample_spectrum(rng, p)
        mu = rng.standard_normal((C, p)) * np.sqrt(lamb)[rng.permutation(p)] ; mu = mu - pi @ mu
        B = (mu * pi[:, None]).T @ mu; rho = np.exp(rng.uniform(np.log(0.1), np.log(10))); mu = mu * np.sqrt(rho * lam.sum() / max(np.trace(B), 1e-12)); B = (mu * pi[:, None]).T @ mu
        pop = np.linalg.eigvalsh(np.diag(lam) + B)[::-1]; c = rng.choice(C, n, p=pi); X = mu[c] + rng.standard_normal((n, p)) * np.sqrt(lam)
    elif kind == "relu":
        q = int(rng.integers(5, p + 1)); s = np.arange(1, q + 1, dtype=float) ** (-rng.uniform(0.0, 2.0)); s = s / s.mean(); W = rng.standard_normal((p, q)) / np.sqrt(q)
        Cm = (W * s) @ W.T; sd = np.sqrt(np.diag(Cm)); R = np.clip(Cm / np.outer(sd, sd), -1, 1); th = np.arccos(R)
        M2 = np.outer(sd, sd) * (np.sin(th) + (np.pi - th) * np.cos(th)) / (2 * np.pi); m = sd / np.sqrt(2 * np.pi)
        pop = np.linalg.eigvalsh(M2 - np.outer(m, m))[::-1]; X = np.maximum((rng.standard_normal((n, q)) * np.sqrt(s)) @ W.T, 0); fam = "relu-" + fam
    else:
        if kind == "gauss": Z = rng.standard_normal((n, p))
        elif kind == "t5": Z = rng.standard_t(5, (n, p)) / np.sqrt(5 / 3)
        elif kind == "elliptical":
            sg = rng.uniform(0.2, 0.8); Z = rng.standard_normal((n, p)) * np.exp(sg * rng.standard_normal((n, 1)) - sg * sg)
        else:
            f = rng.uniform(0.05, 0.5); Z = rng.standard_normal((n, p)) * (rng.random((n, p)) < f) / np.sqrt(f)
        if kind in ("t5", "sparse") and rng.random() < 0.5:
            Q, _ = np.linalg.qr(rng.standard_normal((p, p))); Z = Z @ Q
        X = Z * np.sqrt(lam); pop = lam
    return X, np.maximum(pop, 1e-14 * pop.max()), kind, fam

def _cv_spectrum(A, B, p):
    ellA, Ac, NA = spectrum(A); _, _, Vt = np.linalg.svd(Ac, full_matrices=False); Vt = Vt[:len(ellA)]
    Bc = B - B.mean(0); NB = len(B) - 1; lamcv = ((Bc @ Vt.T) ** 2).sum(0) / NB; rest = max((Bc ** 2).sum() / NB - lamcv.sum(), 0.0)
    full = np.r_[lamcv, np.full(p - len(lamcv), rest / max(p - len(lamcv), 1))] if p > len(lamcv) else lamcv
    return np.maximum(full, 1e-12), ellA

BASE = ["Plug-in", "Ledoit-Wolf linear", "OAS", "Analytical NLS", "Cross-validated PCA", "Half-sample jackknife", "Richardson (n, n/2, n/4)"]
def estimators_features(X, rng):
    n, p = X.shape; ell, Xc, N = spectrum(X); r = len(ell); trS = ell.sum(); trS2 = (ell ** 2).sum(); mu = trS / p
    plug = funcs(ell, p); rn = (Xc ** 2).sum(1)
    d2 = trS2 - p * mu ** 2; b2 = ((rn ** 2).sum() / N ** 2 - trS2 / N); delta = float(np.clip(b2 / max(d2, 1e-300), 0, 1))
    lw = funcs(np.r_[(1 - delta) * ell + delta * mu, np.full(p - r, delta * mu)], p) if delta > 0 else plug
    rho = float(np.clip(((1 - 2 / p) * trS2 + trS ** 2) / max((N + 1 - 2 / p) * (trS2 - trS ** 2 / p), 1e-300), 0, 1))
    oas = funcs(np.r_[(1 - rho) * ell + rho * mu, np.full(p - r, rho * mu)], p) if rho > 0 else plug
    try: nls = funcs(np.maximum(nls_spectrum(ell, p, N), 1e-12), p)
    except Exception: nls = plug.copy()
    cv = np.zeros(3); hs = np.zeros(3); qs_ = np.zeros(3)
    for _ in range(2):
        perm = rng.permutation(n); A, B = X[perm[: n // 2]], X[perm[n // 2:]]
        full, ellA = _cv_spectrum(A, B, p); cv += funcs(full, p) / 2
        ellB, _, _ = spectrum(B); hs += (funcs(ellA, p) + funcs(ellB, p)) / 4
        e1, _, _ = spectrum(A[: len(A) // 2]); e2, _, _ = spectrum(B[: len(B) // 2]); qs_ += (funcs(e1, p) + funcs(e2, p)) / 4
    hs = np.where(np.isfinite(hs), hs, plug); qs_ = np.where(np.isfinite(qs_), qs_, hs)
    jk = 2 * plug - hs; rich = (8 * plug - 6 * hs + qs_) / 3
    E = np.vstack([plug, lw, oas, nls, cv, jk, rich])
    G = Xc @ Xc.T; Gu = np.triu(G, 1); m1 = np.trace(G) / (p * n); m2 = (Gu ** 2).sum() * 2 / (p * n * (n - 1)); m3 = np.trace(Gu @ Gu @ G) / (p * comb(n, 3)) if n >= 3 else np.nan
    upr = np.log(max(p * m1 ** 2 / max(m2, 1e-300), 1e-6)) if m2 > 0 else plug[0]; sk = np.sign(m3) * np.log1p(abs(m3) / max(m1 ** 3, 1e-300))
    gm = (ell[:-1] / np.maximum(ell[1:], 1e-300)); ln = ell / ell.mean(); qs = np.log(np.quantile(ln, np.linspace(0.02, 0.98, 15)) + 1e-12); top = np.log(np.r_[ell[:8], np.full(max(8 - r, 0), ell[-1])] / trS)
    F = np.r_[np.log(N), np.log(p), np.log(p / N), qs, top, E.ravel(), hs, qs_, upr, sk, delta, rho, np.log(rn.var() / rn.mean() ** 2 + 1e-9), np.log(gm[:3] + 1e-12), (X.mean(0) ** 2).sum() / max(trS, 1e-300)]
    return np.where(np.isfinite(F), F, 0.0), E

def sample_task(rng, kind=None, keep_X=False):
    p = int(np.exp(rng.uniform(np.log(30), np.log(400)))); n = int(np.exp(rng.uniform(np.log(30), np.log(500))))
    X, pop, kind, fam = sample_population(rng, p, n, kind); F, E = estimators_features(X, rng)
    return F, E, funcs(pop, p), (kind, fam, n, p), (X if keep_X else None)

def make_batch(seed, m):
    rng = np.random.default_rng(seed); Fs, Es, Ys, Ms = [], [], [], []
    for _ in range(m):
        F, E, y, M, _ = sample_task(rng); Fs.append(F); Es.append(E); Ys.append(y); Ms.append(M)
    return np.array(Fs), np.array(Es), np.array(Ys), Ms
