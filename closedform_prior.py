"""Prior, spectral features and classical estimates of the closed-form correction model.

The populations are the closed-form families of specpfn_lib. Beside the log effective rank and log d90, the classical
estimates and the subsampling curve cover the power-law exponent of the spectrum."""

from math import comb

import numpy as np

import specpfn_lib as S

FUN = S.FUN + ["power-law exponent"]
WEIGHTS = [0.22, 0.08, 0.17, 0.08, 0.18, 0.19, 0.08]  # families in the order of specpfn_lib.CF_KINDS


def exponent(lam, p):
    """minus the least-squares slope of the log eigenvalue against the log rank over ranks from 5% to 50% of p."""
    lam = np.sort(np.asarray(lam, float))[::-1]
    lam = lam[lam > 0]
    r = len(lam)
    lo = max(int(np.ceil(0.05 * p)), 3)
    hi = min(max(int(np.ceil(0.5 * p)), lo + 3), r)
    if hi - lo < 2:
        lo, hi = 1, r
    if hi - lo < 2:
        return np.nan
    i = np.arange(lo, hi + 1)
    return float(-np.polyfit(np.log(i), np.log(lam[lo - 1 : hi]), 1)[0])


def funcs(lam, p):
    """log effective rank, log d90 and power-law exponent of a spectrum."""
    lam = np.asarray(lam, float)
    lam = lam[lam > 0]
    q = lam / lam.sum()
    cs = np.cumsum(np.sort(q)[::-1])
    return np.array([-(q * np.log(q)).sum(), np.log(np.searchsorted(cs, 0.9) + 1.0), exponent(lam, p)])


def sample_population(rng, p, n):
    """sample of n items, eigenvalues of the population covariance and family."""
    kind = S.CF_KINDS[rng.choice(7, p=WEIGHTS)]
    if kind in ("binfactor", "elliptical"):
        X, lam = S.sample_closed_form(rng, p, n, kind)
    elif kind in ("gauss", "t5", "sparse") and rng.random() < 0.3:
        X, lam = S.sample_closed_form(rng, p, n, kind, rotate=False)
    else:
        X, lam = S.sample_closed_form(rng, p, n, kind, near_flat=False)
    return X, np.maximum(lam, 1e-14 * lam.max()), kind


def _cross_validated(A, B, p):
    """eigenvalues from the variances of B along the principal axes of A, and the sample eigenvalues of A."""
    ella, Ac, _ = S.spectrum(A)
    Vt = np.linalg.svd(Ac, full_matrices=False)[2][: len(ella)]
    Bc = B - B.mean(0)
    v = ((Bc @ Vt.T) ** 2).sum(0) / (len(B) - 1)
    rest = max((Bc**2).sum() / (len(B) - 1) - v.sum(), 0.0)
    full = np.r_[v, np.full(p - len(v), rest / max(p - len(v), 1))] if p > len(v) else v
    return np.maximum(full, 1e-12), ella


def estimators_features(X, rng):
    """feature vector and estimates E[k, j] of quantity j by estimator k, in the order of specpfn_lib.BANK."""
    n, p = X.shape
    ell, Xc, N = S.spectrum(X)
    r, tr, tr2 = len(ell), ell.sum(), (ell**2).sum()
    mu, plug, norms = tr / p, funcs(ell, p), (Xc**2).sum(1)
    d2, b2 = tr2 - p * mu**2, (norms**2).sum() / N**2 - tr2 / N
    delta = float(np.clip(b2 / max(d2, 1e-300), 0, 1))
    lw = funcs(np.r_[(1 - delta) * ell + delta * mu, np.full(p - r, delta * mu)], p) if delta > 0 else plug
    rho = float(np.clip(((1 - 2 / p) * tr2 + tr**2) / max((N + 1 - 2 / p) * (tr2 - tr**2 / p), 1e-300), 0, 1))
    oas = funcs(np.r_[(1 - rho) * ell + rho * mu, np.full(p - r, rho * mu)], p) if rho > 0 else plug
    try:
        nls = funcs(np.maximum(S.nls_spectrum(ell, p, N), 1e-12), p)
    except Exception:
        nls = plug.copy()
    cv, half, quarter = np.zeros(3), np.zeros(3), np.zeros(3)
    for _ in range(2):
        perm = rng.permutation(n)
        A, B = X[perm[: n // 2]], X[perm[n // 2 :]]
        full, ella = _cross_validated(A, B, p)
        cv += funcs(full, p) / 2
        half += (funcs(ella, p) + funcs(S.spectrum(B)[0], p)) / 4
        quarter += (funcs(S.spectrum(A[: len(A) // 2])[0], p) + funcs(S.spectrum(B[: len(B) // 2])[0], p)) / 4
    half = np.where(np.isfinite(half), half, plug)
    quarter = np.where(np.isfinite(quarter), quarter, half)
    E = np.vstack([plug, lw, oas, nls, cv, 2 * plug - half, (8 * plug - 6 * half + quarter) / 3])
    # moment estimates from the inner products of the items
    G = Xc @ Xc.T
    Gu = np.triu(G, 1)
    m1, m2 = np.trace(G) / (p * n), (Gu**2).sum() * 2 / (p * n * (n - 1))
    m3 = np.trace(Gu @ Gu @ G) / (p * comb(n, 3)) if n >= 3 else np.nan
    participation = np.log(max(p * m1**2 / max(m2, 1e-300), 1e-6)) if m2 > 0 else plug[0]
    third = np.sign(m3) * np.log1p(abs(m3) / max(m1**3, 1e-300))
    gaps = ell[:-1] / np.maximum(ell[1:], 1e-300)
    quantiles = np.log(np.quantile(ell / ell.mean(), np.linspace(0.02, 0.98, 15)) + 1e-12)
    shares = np.log(np.r_[ell[:8], np.full(max(8 - r, 0), ell[-1])] / tr)
    F = np.r_[
        np.log(N),
        np.log(p),
        np.log(p / N),
        quantiles,
        shares,
        E.ravel(),
        half,
        quarter,
        participation,
        third,
        delta,
        rho,
        np.log(norms.var() / norms.mean() ** 2 + 1e-9),
        np.log(gaps[:3] + 1e-12),
        (X.mean(0) ** 2).sum() / max(tr, 1e-300),
    ]
    F = np.r_[np.where(np.isfinite(F), F, 0.0), S.marginal_features(X)]
    # moment method of Kong and Valiant; Richardson extrapolation where the linear program has no solution
    try:
        lam = S.kv_spectrum(Xc)
        kv = funcs(np.maximum(lam, 1e-12), p) if lam is not None else None
    except Exception:
        kv = None
    solved = kv is not None and np.all(np.isfinite(kv))
    if not solved:
        kv = E[-1].copy()
    F = np.r_[F, kv, float(solved)]
    return np.where(np.isfinite(F), F, 0.0), np.vstack([E, kv])


def make_examples(seed, m):
    """m examples with 30 to 400 units and 30 to 500 items."""
    rng = np.random.default_rng(seed)
    Fs, Es, Ys, Ms = [], [], [], []
    for _ in range(m):
        p = int(np.exp(rng.uniform(np.log(30), np.log(400))))
        n = int(np.exp(rng.uniform(np.log(30), np.log(500))))
        X, lam, kind = sample_population(rng, p, n)
        F, E = estimators_features(X, rng)
        Fs.append(F)
        Es.append(E)
        Ys.append(funcs(lam, p))
        Ms.append((kind, n, p))
    return np.array(Fs), np.array(Es), np.array(Ys), Ms
