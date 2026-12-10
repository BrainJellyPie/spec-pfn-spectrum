"""Closed-form prior: spectral functionals, spectrum families and classical spectrum estimators for the closed-form correction model."""
import numpy as np
from scipy.optimize import linprog

def functionals(lam):
    """log participation ratio, log effective rank (exp of spectral entropy), log number of components for 90% variance."""
    lam = np.asarray(lam, float); lam = lam[lam > 0]; s = lam.sum(); q = lam / s
    cs = np.cumsum(np.sort(q)[::-1])
    return np.array([np.log(s ** 2 / (lam ** 2).sum()), -(q * np.log(q)).sum(), np.log(np.searchsorted(cs, 0.9) + 1.0)])

def functionals_atoms(t, cnt):
    """same functionals for a spectrum given as atoms t with (possibly fractional) multiplicities cnt."""
    m = (cnt > 1e-12) & (t > 0); t = t[m]; cnt = cnt[m]; s = (cnt * t).sum(); q = t / s
    o = np.argsort(-t); cum = np.cumsum((cnt * q)[o]); k = np.searchsorted(cum, 0.9)
    prev = cum[k - 1] if k > 0 else 0.0; k = min(k, len(t) - 1)
    d90 = cnt[o][:k].sum() + (0.9 - prev) / q[o][k]
    return np.array([np.log(s ** 2 / (cnt * t ** 2).sum()), -(cnt * q * np.log(q)).sum(), np.log(max(d90, 1.0))])

def sample_spectrum(rng, p, fam=None):
    fam = fam or ["power", "exp", "spiked", "step", "powerspike"][rng.choice(5, p=[.3, .2, .2, .15, .15])]
    i = np.arange(1, p + 1, dtype=float)
    if fam == "power": lam = i ** (-rng.uniform(0.2, 2.5))
    elif fam == "exp": lam = np.exp(-i / np.exp(rng.uniform(np.log(2), np.log(p)))) + np.exp(rng.uniform(np.log(1e-4), np.log(0.1)))
    elif fam == "spiked":
        k = int(rng.integers(1, 21)); lam = np.exp(rng.uniform(0, 1.0) * rng.standard_normal(p)); lam[:k] = lam.mean() * np.exp(rng.uniform(np.log(2), np.log(100), k))
    elif fam == "step":
        m = int(rng.integers(2, 6)); cuts = np.sort(rng.choice(np.arange(1, p), m - 1, replace=False)); lev = np.sort(np.exp(rng.uniform(np.log(0.01), 0, m)))[::-1]
        lam = np.repeat(lev, np.diff(np.r_[0, cuts, p]))
    else:
        lam = i ** (-rng.uniform(0.2, 1.5)); k = int(rng.integers(1, 11)); lam[:k] *= np.exp(rng.uniform(np.log(1.5), np.log(30), k))
    lam = lam * np.exp(rng.uniform(0, 0.3) * rng.standard_normal(p))
    return np.sort(lam)[::-1] / lam.mean(), fam

def sample_data(rng, lam, n):
    p = len(lam); kind = ["gauss", "t5", "elliptical", "sparse"][rng.choice(4, p=[.5, .15, .2, .15])]
    if kind == "gauss": Z = rng.standard_normal((n, p))
    elif kind == "t5": Z = rng.standard_t(5, (n, p)) / np.sqrt(5 / 3)
    elif kind == "elliptical":
        s = rng.uniform(0.2, 0.8); Z = rng.standard_normal((n, p)) * np.exp(s * rng.standard_normal((n, 1)) - s * s)   # E[tau]=1
    else:
        f = rng.uniform(0.05, 0.5); Z = rng.standard_normal((n, p)) * (rng.random((n, p)) < f) / np.sqrt(f)
    if kind in ("t5", "sparse") and rng.random() < 0.5:
        Q, _ = np.linalg.qr(rng.standard_normal((p, p))); Z = Z @ Q
    return Z * np.sqrt(lam)[None, :], kind

def spectrum(X):
    Xc = X - X.mean(0); N = X.shape[0] - 1
    s = np.linalg.svd(Xc, compute_uv=False); ell = s ** 2 / N
    return ell[:min(N, X.shape[1])], Xc, N

def nls_spectrum(ell, p, N):
    """Ledoit & Wolf (2020) analytical nonlinear shrinkage eigenvalues (re-implemented from the published formulas)."""
    lam = np.sort(ell); lam = lam[lam > 1e-12 * lam.max()]; r = len(lam); h = N ** (-1 / 3)
    H = h * lam[None, :]; x = (lam[:, None] - lam[None, :]) / H
    ft = (3 / 4 / np.sqrt(5)) * np.mean(np.maximum(1 - x ** 2 / 5, 0) / H, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        Ht = (-3 / 10 / np.pi) * x + (3 / 4 / np.sqrt(5) / np.pi) * (1 - x ** 2 / 5) * np.log(np.abs((np.sqrt(5) - x) / (np.sqrt(5) + x)))
    bad = ~np.isfinite(Ht); Ht[bad] = (-3 / 10 / np.pi) * x[bad]
    Hf = np.mean(Ht / H, axis=1); c = p / N
    if p <= N:
        return lam / ((np.pi * c * lam * ft) ** 2 + (1 - c - np.pi * c * lam * Hf) ** 2)
    Hf0 = (1 / np.pi) * (3 / 10 / h ** 2 + 3 / 4 / np.sqrt(5) / h * (1 - 1 / 5 / h ** 2) * np.log((1 + np.sqrt(5) * h) / (1 - np.sqrt(5) * h))) * np.mean(1 / lam)
    d0 = 1 / (np.pi * (p - r) / N * Hf0); d1 = lam / (np.pi ** 2 * lam ** 2 * (ft ** 2 + Hf ** 2))
    return np.r_[np.full(p - r, d0), d1]

def mp_lp(ell, p, N, K=50, J=40):
    """Population spectrum by inverting the Marchenko-Pastur equation with a linear programme (El Karoui 2008 style, re-implemented)."""
    m1 = ell.sum() / p; l = ell / m1; lc = np.r_[l, np.zeros(max(N - len(l), 0))]; lmax = l.max(); g = p / N
    u = np.linspace(0, 1.1 * lmax, J); zs = np.r_[u + 1j * 0.03 * lmax, u + 1j * 0.2 * lmax]
    v = np.array([np.mean(1.0 / (lc - z)) for z in zs])
    t = np.exp(np.linspace(np.log(1e-3), np.log(1.2 * lmax), K))
    A = g * t[None, :] / (1 + t[None, :] * v[:, None]); b = zs + 1 / v
    Aub = np.vstack([np.c_[A.real, -np.ones(len(zs))], np.c_[-A.real, -np.ones(len(zs))], np.c_[A.imag, -np.ones(len(zs))], np.c_[-A.imag, -np.ones(len(zs))]])
    bub = np.r_[b.real, -b.real, b.imag, -b.imag]
    r = linprog(np.r_[np.zeros(K), 1.0], A_ub=Aub, b_ub=bub, A_eq=np.r_[np.ones(K), 0.0][None, :], b_eq=[1.0], bounds=[(0, None)] * (K + 1), method="highs")
    if r.status != 0: return np.full(3, np.nan)
    return functionals_atoms(t, p * r.x[:K])

BASE = ["Plug-in", "Ledoit-Wolf linear", "OAS", "Analytical NLS", "Gaussian moment (PR only)", "U-statistic moment (PR only)", "Cross-validated PCA", "Half-sample jackknife"]
def estimators_features(X, rng):
    n, p = X.shape; ell, Xc, N = spectrum(X); r = len(ell); trS = ell.sum(); trS2 = (ell ** 2).sum(); mu = trS / p
    plug = functionals(ell)
    rn = (Xc ** 2).sum(1)                                           # squared row norms
    d2 = trS2 - p * mu ** 2; b2 = ((rn ** 2).sum() / N ** 2 - trS2 / N)
    delta = float(np.clip(b2 / max(d2, 1e-300), 0, 1))
    lw = functionals(np.r_[(1 - delta) * ell + delta * mu, np.full(p - r, delta * mu)]) if delta > 0 else plug
    rho = float(np.clip(((1 - 2 / p) * trS2 + trS ** 2) / max((N + 1 - 2 / p) * (trS2 - trS ** 2 / p), 1e-300), 0, 1))
    oas = functionals(np.r_[(1 - rho) * ell + rho * mu, np.full(p - r, rho * mu)]) if rho > 0 else plug
    try: nls = functionals(np.maximum(nls_spectrum(ell, p, N), 1e-12))
    except Exception: nls = plug.copy()
    t2 = N ** 2 / ((N - 1) * (N + 2)) * (trS2 - trS ** 2 / N); gm = np.log(trS ** 2 / max(t2, 1e-300)) if t2 > 0 else plug[0]
    G = Xc @ Xc.T; off2 = ((G ** 2).sum() - (np.diag(G) ** 2).sum()) / (n * (n - 1)); offn = (rn.sum() ** 2 - (rn ** 2).sum()) / (n * (n - 1))
    um = np.log(offn / max(off2, 1e-300)) if off2 > 0 else plug[0]
    cv = np.zeros(3); hs = np.zeros(3)
    for _ in range(2):
        perm = rng.permutation(n); A, B = X[perm[: n // 2]], X[perm[n // 2:]]
        ellA, Ac, NA = spectrum(A); _, _, Vt = np.linalg.svd(Ac, full_matrices=False); Vt = Vt[:len(ellA)]
        Bc = B - B.mean(0); NB = len(B) - 1; lamcv = ((Bc @ Vt.T) ** 2).sum(0) / NB; rest = max((Bc ** 2).sum() / NB - lamcv.sum(), 0.0)
        full = np.r_[lamcv, np.full(p - len(lamcv), rest / max(p - len(lamcv), 1))] if p > len(lamcv) else lamcv
        cv += functionals(np.maximum(full, 1e-12)) / 2
        ellB, _, _ = spectrum(B); hs += (functionals(ellA) + functionals(ellB)) / 4
    jk = 2 * plug - hs
    E = np.vstack([plug, lw, oas, nls, [gm, np.nan, np.nan], [um, np.nan, np.nan], cv, jk])            # (8 estimators, 3 functionals)
    ln = ell / ell.mean(); qs = np.log(np.quantile(ln, np.linspace(0.02, 0.98, 15)) + 1e-12); top = np.log(np.r_[ell[:8], np.full(max(8 - r, 0), ell[-1])] / trS)
    F = np.r_[np.log(N), np.log(p), np.log(p / N), qs, top, plug, lw, oas, nls, gm, um, cv, hs, delta, rho, np.log(rn.var() / rn.mean() ** 2 + 1e-9)]
    return F, E

def sample_task(rng, fam=None):
    p = int(np.exp(rng.uniform(np.log(50), np.log(400)))); n = int(np.exp(rng.uniform(np.log(30), np.log(300))))
    lam, fam = sample_spectrum(rng, p, fam); X, kind = sample_data(rng, lam, n)
    F, E = estimators_features(X, rng)
    return F, E, functionals(lam), (fam, kind, n, p), X

def make_batch(seed, m):
    rng = np.random.default_rng(seed); Fs, Es, Ys, Ms = [], [], [], []
    for _ in range(m):
        F, E, y, M, _ = sample_task(rng); Fs.append(F); Es.append(E); Ys.append(y); Ms.append(M)
    return np.array(Fs), np.array(Es), np.array(Ys), Ms
