"""Spec-PFN: spectral quantities, the mixed prior, the spectral features and the classical estimators.

The quantities are the logarithms of the effective rank and of d90. They are computed from the eigenvalues of the
covariance or, for the Vendi score, of the second-moment matrix of items scaled to unit length (center=False).
The prior contains closed-form populations, whose covariance is known, and generator-based populations (random deep
networks, random convolutional features, tables with categorical columns), whose covariance is computed from all items.
"""

import glob
import json
import os
import zlib
import numpy as np
from math import comb
from scipy.optimize import linprog

FUN = ["log effective rank", "log d90"]
WORK, RESULTS = os.environ.get("SPEC_WORKDIR", "work"), os.environ.get("SPEC_OUT", "results")


def manifest(folder="pops"):
    """description of every population stored in a folder of the working directory."""
    man = {}
    for f in sorted(glob.glob(f"{WORK}/{folder}/manifest*.json")):
        man.update(json.load(open(f)))
    return man


def stream(name, n, k, tag=7):
    """random generator for sample k of n items from the population `name`."""
    return np.random.default_rng([zlib.crc32(name.encode()), n, k, tag])


# ---------------------------------------- quantities
def funcs(lam):
    """log effective rank and log d90 of a spectrum."""
    lam = np.asarray(lam, float)
    lam = lam[lam > 0]
    q = lam / lam.sum()
    cs = np.cumsum(np.sort(q)[::-1])
    return np.array([-(q * np.log(q)).sum(), np.log(np.searchsorted(cs, 0.9 - 1e-12) + 1.0)])


def spectrum(X, center=True):
    Xc = X - X.mean(0) if center else X
    N = X.shape[0] - (1 if center else 0)
    s = np.linalg.svd(Xc, compute_uv=False)
    ell = s**2 / N
    return ell[: min(N, X.shape[1])], Xc, N


def pop_truth(X, center=True):
    """eigenvalues of a finite population, computed from all items."""
    Xc = X - X.mean(0) if center else X
    C = (Xc.T @ Xc) / len(X)
    lam = np.linalg.eigvalsh((C + C.T) / 2)[::-1]
    return np.maximum(lam, 1e-14 * max(lam[0], 1e-300))


# ---------------------------------------- spectra
def sample_spectrum(rng, p, near_flat=True):
    if near_flat and rng.random() < 0.15:
        lam = np.exp(rng.uniform(0, 0.5) * rng.standard_normal(p)) * np.arange(1, p + 1, dtype=float) ** (
            -rng.uniform(0, 0.3)
        )
        return np.sort(lam)[::-1] / lam.mean(), "flat"
    fam = ["power", "exp", "spiked", "step", "powerspike"][rng.choice(5, p=[0.3, 0.2, 0.2, 0.15, 0.15])]
    i = np.arange(1, p + 1, dtype=float)
    if fam == "power":
        lam = i ** (-rng.uniform(0.2, 2.5))
    elif fam == "exp":
        lam = np.exp(-i / np.exp(rng.uniform(np.log(2), np.log(p)))) + np.exp(rng.uniform(np.log(1e-4), np.log(0.1)))
    elif fam == "spiked":
        k = int(rng.integers(1, 21))
        lam = np.exp(rng.uniform(0, 1.0) * rng.standard_normal(p))
        lam[:k] = lam.mean() * np.exp(rng.uniform(np.log(2), np.log(100), min(k, p)))
    elif fam == "step":
        m = int(rng.integers(2, 6))
        cuts = np.sort(rng.choice(np.arange(1, p), min(m - 1, p - 1), replace=False))
        lev = np.sort(np.exp(rng.uniform(np.log(0.01), 0, len(cuts) + 1)))[::-1]
        lam = np.repeat(lev, np.diff(np.r_[0, cuts, p]))
    else:
        lam = i ** (-rng.uniform(0.2, 1.5))
        k = int(rng.integers(1, 11))
        lam[:k] *= np.exp(rng.uniform(np.log(1.5), np.log(30), min(k, p)))
    lam = lam * np.exp(rng.uniform(0, 0.3) * rng.standard_normal(p))
    return np.sort(lam)[::-1] / lam.mean(), fam


# ---------------------------------------- closed-form populations
CF_KINDS = ["gauss", "t5", "elliptical", "sparse", "cluster", "relu", "binfactor"]
FAMILY_GROUPS = {
    "deep networks": ["deepnet"],
    "convolutional features": ["conv"],
    "tabular": ["tabular"],
    "clusters": ["cluster"],
    "ReLU features": ["relu"],
    "Gaussian-type": ["gauss", "t5", "elliptical", "sparse"],
    "binary factor": ["binfactor"],
}


def sample_closed_form(rng, p, n, kind, near_flat=True, rotate=True):
    """data X (n x p) and the eigenvalues of the population covariance."""
    if kind == "binfactor":
        k = int(rng.integers(1, 21))
        s = np.arange(1, k + 1, dtype=float) ** (-rng.uniform(0, 1.5))
        W = rng.standard_normal((p, k)) * np.sqrt(s) * np.exp(rng.uniform(np.log(0.1), np.log(3))) / np.sqrt(k)
        pi = np.exp(rng.uniform(np.log(0.003), np.log(0.5), p))
        nb = int(p * rng.uniform(0.2, 1.0))
        isb = np.zeros(p, bool)
        isb[rng.choice(p, nb, replace=False)] = True
        e = np.where(isb, ((rng.random((n, p)) < pi) - pi) / np.sqrt(pi * (1 - pi)), rng.standard_normal((n, p)))
        X = rng.standard_normal((n, k)) @ W.T + e
        return X, np.linalg.eigvalsh(W @ W.T + np.eye(p))[::-1]
    lam, _ = sample_spectrum(rng, p, near_flat)
    if kind == "cluster":
        C = int(rng.integers(2, 31))
        pi = rng.dirichlet(np.ones(C) * rng.uniform(0.3, 3))
        lamb, _ = sample_spectrum(rng, p, near_flat)
        mu = rng.standard_normal((C, p)) * np.sqrt(lamb)[rng.permutation(p)]
        mu = mu - pi @ mu
        B = (mu * pi[:, None]).T @ mu
        rho = np.exp(rng.uniform(np.log(0.1), np.log(10)))
        mu = mu * np.sqrt(rho * lam.sum() / max(np.trace(B), 1e-12))
        B = (mu * pi[:, None]).T @ mu
        c = rng.choice(C, n, p=pi)
        return mu[c] + rng.standard_normal((n, p)) * np.sqrt(lam), np.linalg.eigvalsh(np.diag(lam) + B)[::-1]
    if kind == "relu":
        q = int(rng.integers(5, p + 1))
        s = np.arange(1, q + 1, dtype=float) ** (-rng.uniform(0.0, 2.0))
        s = s / s.mean()
        W = rng.standard_normal((p, q)) / np.sqrt(q)
        Cm = (W * s) @ W.T
        sd = np.sqrt(np.diag(Cm))
        R = np.clip(Cm / np.outer(sd, sd), -1, 1)
        th = np.arccos(R)
        M2 = np.outer(sd, sd) * (np.sin(th) + (np.pi - th) * np.cos(th)) / (2 * np.pi)
        m = sd / np.sqrt(2 * np.pi)
        X = np.maximum((rng.standard_normal((n, q)) * np.sqrt(s)) @ W.T, 0)
        return X, np.linalg.eigvalsh(M2 - np.outer(m, m))[::-1]
    if kind == "elliptical":
        sg = rng.uniform(0.05, 1.0)
        X = rng.standard_normal((n, p)) * np.exp(sg * rng.standard_normal((n, 1)) - sg * sg) * np.sqrt(lam)
        return X, lam
    if kind == "gauss":
        Z = rng.standard_normal((n, p))
    elif kind == "t5":
        Z = rng.standard_t(5, (n, p)) / np.sqrt(5 / 3)
    else:  # sparse
        f = rng.uniform(0.05, 0.5)
        Z = rng.standard_normal((n, p)) * (rng.random((n, p)) < f) / np.sqrt(f)
    if rotate and kind in ("t5", "sparse") and rng.random() < 0.5:
        Q, _ = np.linalg.qr(rng.standard_normal((p, p)))
        Z = Z @ Q
    return Z * np.sqrt(lam), lam


# ---------------------------------------- generator-based populations
def _gelu(z):
    return 0.5 * z * (1 + np.tanh(0.7978845608 * (z + 0.044715 * z**3)))


ACTS = {
    "relu": lambda z: np.maximum(z, 0),
    "gelu": _gelu,
    "tanh": np.tanh,
    "leaky": lambda z: np.where(z > 0, z, 0.1 * z),
    "softplus": lambda z: np.logaddexp(0, z),
}


def structured_weight(rng, fan_in, fan_out):
    """weight matrix V diag(s) U^T with power-law singular values, as in trained layers."""
    k = min(fan_in, fan_out)
    s = np.arange(1, k + 1, dtype=float) ** (-rng.uniform(0, 1.5))
    s *= np.sqrt(k / (s**2).sum())
    V, _ = np.linalg.qr(rng.standard_normal((fan_in, k)))
    U, _ = np.linalg.qr(rng.standard_normal((fan_out, k)))
    return (V * s) @ U.T * np.sqrt(2.0 * fan_out / k) * np.exp(rng.uniform(np.log(0.6), np.log(1.6)))


def latent_inputs(rng, N):
    d0 = int(np.exp(rng.uniform(np.log(2), np.log(256))))
    t = ["mog", "manifold", "heavy", "spec"][rng.choice(4, p=[0.35, 0.25, 0.15, 0.25])]
    if t == "mog":
        C = int(rng.integers(2, 41))
        pi = rng.dirichlet(np.ones(C) * rng.uniform(0.3, 3))
        mu = rng.standard_normal((C, d0)) * np.exp(rng.uniform(np.log(0.3), np.log(3)))
        sc = np.exp(rng.uniform(-1, 0.5, (C, d0)))
        c = rng.choice(C, N, p=pi)
        Z = mu[c] + rng.standard_normal((N, d0)) * sc[c]
    elif t == "manifold":
        m = int(rng.integers(1, 9))
        T = rng.uniform(-1, 1, (N, m)) if rng.random() < 0.5 else rng.standard_normal((N, m))
        Om = rng.standard_normal((m, d0)) * np.exp(rng.uniform(np.log(0.3), np.log(3)))
        Z = np.cos(T @ Om + rng.uniform(0, 2 * np.pi, d0)) + 0.05 * np.exp(rng.uniform(-2, 1)) * rng.standard_normal(
            (N, d0)
        )
    elif t == "heavy":
        lam, _ = sample_spectrum(rng, d0)
        Z = rng.standard_t(rng.uniform(2.5, 6), (N, d0)) * np.sqrt(lam)
    else:
        lam, _ = sample_spectrum(rng, d0)
        Z = rng.standard_normal((N, d0)) * np.sqrt(lam)
    Z = Z - Z.mean(0)
    return Z / (Z.std() + 1e-12), t


def deepnet_population(rng, p, N):
    Z, lt = latent_inputs(rng, N)
    L = int(rng.integers(1, 5))
    act = list(ACTS)[rng.choice(5, p=[0.35, 0.25, 0.15, 0.15, 0.10])]
    f = ACTS[act]
    norm = ["none", "layer", "batch"][rng.choice(3, p=[0.5, 0.25, 0.25])]
    resid = rng.random() < 0.3
    h = Z
    widths = [int(np.exp(rng.uniform(np.log(32), np.log(512)))) for _ in range(L - 1)] + [p]
    pre_read = rng.random() < 0.25
    noise = np.exp(rng.uniform(np.log(1e-3), np.log(1.0))) if rng.random() < 0.6 else 0.0
    for l, w in enumerate(widths):
        W = structured_weight(rng, h.shape[1], w)
        if noise > 0:
            h = h + noise * h.std() * rng.standard_normal(h.shape)
        pre = h @ W + rng.standard_normal(w) * rng.uniform(0, 0.5)
        if norm == "layer":
            pre = (pre - pre.mean(1, keepdims=True)) / (pre.std(1, keepdims=True) + 1e-6)
        elif norm == "batch":
            pre = (pre - pre.mean(0)) / (pre.std(0) + 1e-6)
        if l == len(widths) - 1 and pre_read:
            h = pre
            break
        hn = f(pre)
        h = h + hn if (resid and hn.shape == h.shape) else hn
    return h, "deepnet-%s-%s" % (act, lt)


def _random_field(rng, N, H, beta, chans):
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(H)[None, :]
    amp = 1.0 / np.maximum(np.sqrt(fx**2 + fy**2), 1.0 / H) ** (beta / 2)
    out = []
    for _ in range(chans):
        G = np.fft.fft2(rng.standard_normal((N, H, H))) * amp
        out.append(np.real(np.fft.ifft2(G)))
    I = np.stack(out, 1)
    if chans > 1:
        M = np.eye(chans) + rng.uniform(0, 1.5) * rng.standard_normal((chans, chans)) / chans
        I = np.einsum("nchw,dc->ndhw", I, M)
    I = I / (I.std() + 1e-12)
    w = rng.random()
    if w < 0.3:
        I = np.tanh(2 * I)
    elif w < 0.5:
        I = (I > rng.normal(0.5, 0.3)).astype(float) + 0.05 * rng.standard_normal(I.shape)
    return I


def conv_population(rng, p_target, N):
    """random convolutional features with g x g pooling of random images; the number of units is filters * g^2."""
    N = min(N, 6000)
    H = int(rng.choice([12, 16, 20], p=[0.4, 0.4, 0.2]))
    chans = int(rng.choice([1, 3]))
    I = _random_field(rng, N, H, rng.uniform(0.5, 3.0), chans).astype(np.float32)
    k = int(rng.choice([3, 5], p=[0.7, 0.3]))
    g = int(np.clip(np.ceil(np.sqrt(p_target / 64)), 1, 4))
    F = int(np.clip(round(p_target / g**2), 2, 96))
    Wf = rng.standard_normal((F, chans, k, k)) / np.sqrt(chans * k * k)
    if rng.random() < 0.5:  # smooth, oriented filters
        yy, xx = np.mgrid[:k, :k] - (k - 1) / 2
        th = rng.uniform(0, np.pi, F)[:, None, None, None]
        fr = rng.uniform(0.2, 1.5, F)[:, None, None, None]
        Wf = np.cos(fr * (xx * np.cos(th) + yy * np.sin(th)) + rng.uniform(0, 6.3, F)[:, None, None, None]) * np.exp(
            -(xx**2 + yy**2) / k
        )
        Wf = Wf * rng.standard_normal((F, chans, 1, 1))
    Wm = Wf.reshape(F, -1).T.astype(np.float32)
    bias = rng.normal(0, 0.3, F).astype(np.float32)
    act = ACTS[["relu", "gelu", "tanh"][rng.choice(3, p=[0.6, 0.25, 0.15])]]
    use_max = rng.random() < 0.3
    Ho = H - k + 1
    Hp = Ho - Ho % g
    out = []
    for a in range(0, N, 1000):
        P = np.lib.stride_tricks.sliding_window_view(I[a : a + 1000], (k, k), axis=(2, 3))  # b, c, H', W', k, k
        b = P.shape[0]
        P = P.transpose(0, 2, 3, 1, 4, 5).reshape(b * Ho * Ho, -1)
        Rm = act(P @ Wm + bias).reshape(b, Ho, Ho, F)[:, :Hp, :Hp].reshape(b, g, Hp // g, g, Hp // g, F)
        out.append((Rm.max((2, 4)) if use_max else Rm.mean((2, 4))).reshape(b, -1))
    return np.vstack(out).astype(np.float64), "conv"


def tabular_population(rng, p_target, N):
    k = int(rng.integers(1, 11))
    Z = rng.standard_normal((N, k))
    ncat = int(rng.integers(0, 7))
    levels = [int(np.exp(rng.uniform(np.log(2), np.log(40)))) for _ in range(ncat)]
    ncont = max(p_target - sum(levels), 3)
    A = rng.standard_normal((k, ncont)) * np.exp(rng.uniform(-1.5, 0.5, ncont))
    Xc = Z @ A + rng.standard_normal((N, ncont)) * np.exp(rng.uniform(-1, 1, ncont))
    sk = rng.random(ncont) < rng.uniform(0, 0.5)
    Xc[:, sk] = np.exp(np.clip(Xc[:, sk], -5, 5))
    cols = [Xc]
    for Lv in levels:
        B = rng.standard_normal((k, Lv)) * rng.uniform(0, 2)
        lo = Z @ B + rng.standard_normal(Lv) * rng.uniform(0, 2)
        P = np.exp(lo - lo.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        c = (P.cumsum(1) > rng.random((N, 1))).argmax(1)
        cols.append(np.eye(Lv)[c])
    X = np.hstack(cols)
    if rng.random() < 0.7:
        sd = X.std(0)
        X = (X - X.mean(0)) / np.where(sd > 0, sd, 1)
    return X, "tabular"


def generated_population(rng, kind, p, N):
    if kind == "deepnet":
        return deepnet_population(rng, p, N)
    if kind == "conv":
        return conv_population(rng, p, N)
    return tabular_population(rng, p, N)


# ---------------------------------------- classical estimators (bank)
def atoms_to_spectrum(t, cnt, p):
    o = np.argsort(-t)
    t = t[o]
    c = np.maximum(cnt[o], 0)
    edges = np.cumsum(c) / c.sum() * p
    k = np.searchsorted(edges, np.arange(p) + 0.5)
    return t[np.minimum(k, len(t) - 1)]


def kv_spectrum(Xc, k=6, T=200):
    """spectrum of Kong and Valiant: moments from the strictly upper triangle of the Gram matrix, matched by a linear
    program.
    """
    n, p = Xc.shape
    A = Xc @ Xc.T
    G = np.triu(A, 1)
    M = np.eye(n)
    al = []
    for i in range(1, k + 1):
        al.append(np.trace(M @ A) / (p * comb(n, i)))
        M = M @ G
    al = np.array(al)
    sc = al[0]
    a = al / sc ** np.arange(1, k + 1)
    ell = np.linalg.svd(Xc, compute_uv=False) ** 2 / max(n - 1, 1) / sc
    xmax = max(ell.max(), 2.0)
    x = np.exp(np.linspace(np.log(1e-3), np.log(xmax), T))
    V = np.array([x**i for i in range(1, k + 1)])
    w = 1.0 / (np.abs(a) + 1e-9)
    Aub = np.vstack([np.c_[V, -np.eye(k)], np.c_[-V, -np.eye(k)]])
    r = linprog(
        np.r_[np.zeros(T), w],
        A_ub=Aub,
        b_ub=np.r_[a, -a],
        A_eq=np.r_[np.ones(T), np.zeros(k)][None, :],
        b_eq=[1.0],
        bounds=[(0, None)] * (T + k),
        method="highs",
    )
    if r.status != 0:
        return None
    return atoms_to_spectrum(x, r.x[:T], p)


def nls_spectrum(ell, p, N):
    """eigenvalues of analytical nonlinear shrinkage (Ledoit and Wolf 2020), closed form; used in the estimator bank."""
    lam = np.sort(ell)
    lam = lam[lam > 1e-12 * lam.max()]
    r = len(lam)
    h = N ** (-1 / 3)
    H = h * lam[None, :]
    x = (lam[:, None] - lam[None, :]) / H
    ft = (3 / 4 / np.sqrt(5)) * np.mean(np.maximum(1 - x**2 / 5, 0) / H, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        Ht = (-3 / 10 / np.pi) * x + (3 / 4 / np.sqrt(5) / np.pi) * (1 - x**2 / 5) * np.log(
            np.abs((np.sqrt(5) - x) / (np.sqrt(5) + x))
        )
    bad = ~np.isfinite(Ht)
    Ht[bad] = (-3 / 10 / np.pi) * x[bad]
    Hf = np.mean(Ht / H, axis=1)
    c = p / N
    if p <= N:
        return lam / ((np.pi * c * lam * ft) ** 2 + (1 - c - np.pi * c * lam * Hf) ** 2)
    Hf0 = (
        (1 / np.pi)
        * (
            3 / 10 / h**2
            + 3 / 4 / np.sqrt(5) / h * (1 - 1 / 5 / h**2) * np.log((1 + np.sqrt(5) * h) / (1 - np.sqrt(5) * h))
        )
        * np.mean(1 / lam)
    )
    d0 = 1 / (np.pi * (p - r) / N * Hf0)
    d1 = lam / (np.pi**2 * lam**2 * (ft**2 + Hf**2))
    return np.r_[np.full(p - r, d0), d1]


def _hilbert_kernel(x):
    """Hilbert transform of the Epanechnikov kernel (Ledoit and Wolf 2020, eq. 4.7), with the asymptotic series
    -(1/pi)(1/x + 1/x^3 + 15/(7 x^5)) for |x| > 100."""
    out = np.empty_like(x)
    big = np.abs(x) > 100
    xs = x[~big]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (-3 / 10 / np.pi) * xs + (3 / 4 / np.sqrt(5) / np.pi) * (1 - xs**2 / 5) * np.log(
            np.abs((np.sqrt(5) - xs) / (np.sqrt(5) + xs))
        )
    bad = ~np.isfinite(v)
    v[bad] = (-3 / 10 / np.pi) * xs[bad]
    out[~big] = v
    xb = x[big]
    out[big] = (-1 / np.pi) * (1 / xb + 1 / xb**3 + (15 / 7) / xb**5)
    return out


def nls_spectrum_series(ell, p, N):
    """eigenvalues of analytical nonlinear shrinkage with the asymptotic series of the kernel for large arguments; used
    as a comparison method and as the start of simulation-based inversion. For p <= N, the formula is applied in the
    span of the sample (c = r / N), and for p > N the null eigenvalues are treated as in the publication.
    """
    lam = np.sort(np.asarray(ell, float))
    lam = lam[lam > 1e-12 * lam.max()]
    r = len(lam)
    h = N ** (-1 / 3)
    H = h * lam[None, :]
    x = (lam[:, None] - lam[None, :]) / H
    ft = (3 / 4 / np.sqrt(5)) * np.mean(np.maximum(1 - x**2 / 5, 0) / H, axis=1)
    Hf = np.mean(_hilbert_kernel(x) / H, axis=1)
    if p <= N:
        c = r / N
        return lam / ((np.pi * c * lam * ft) ** 2 + (1 - c - np.pi * c * lam * Hf) ** 2)
    Hf0 = (
        (1 / np.pi)
        * (
            3 / 10 / h**2
            + 3 / 4 / np.sqrt(5) / h * (1 - 1 / 5 / h**2) * np.log((1 + np.sqrt(5) * h) / (1 - np.sqrt(5) * h))
        )
        * np.mean(1 / lam)
    )
    d0 = 1 / (np.pi * (p - r) / N * Hf0)
    d1 = lam / (np.pi**2 * lam**2 * (ft**2 + Hf**2))
    return np.r_[np.full(p - r, d0), d1]


def nonlinear_shrinkage(X, center=True):
    """both quantities from the nonlinear shrinkage spectrum of a sample."""
    ell, _, N = spectrum(X, center)
    return funcs(np.maximum(nls_spectrum_series(ell, X.shape[1], N), 1e-12))


def _cv_spectrum(A, B, p, center):
    ellA, Ac, NA = spectrum(A, center)
    _, _, Vt = np.linalg.svd(Ac, full_matrices=False)
    Vt = Vt[: len(ellA)]
    Bc = B - B.mean(0) if center else B
    NB = len(B) - (1 if center else 0)
    lamcv = ((Bc @ Vt.T) ** 2).sum(0) / NB
    rest = max((Bc**2).sum() / NB - lamcv.sum(), 0.0)
    full = np.r_[lamcv, np.full(p - len(lamcv), rest / max(p - len(lamcv), 1))] if p > len(lamcv) else lamcv
    return np.maximum(full, 1e-12), ellA


BANK = [
    "Plug-in",
    "Ledoit-Wolf",
    "OAS",
    "Nonlinear shrinkage",
    "Cross-validated PCA",
    "Half-sample jackknife",
    "Richardson extrapolation",
    "Kong-Valiant",
]


def marginal_features(X):
    sd = X.std(0)
    ok = sd > 0
    if ok.sum() == 0:
        return np.zeros(6)
    Z = (X[:, ok] - X[:, ok].mean(0)) / sd[ok]
    sk = (Z**3).mean(0)
    ku = (Z**4).mean(0)
    return np.array(
        [
            (X == 0).mean(),
            (X < 0).mean(),
            np.median(sk),
            np.abs(sk).mean(),
            np.log(np.median(ku)),
            np.log(np.quantile(ku, 0.9)),
        ]
    )


def estimators_features(X, rng, center=True):
    """feature vector and estimates E[k, j] of quantity j by estimator k of the bank."""
    n, p = X.shape
    ell, Xc, N = spectrum(X, center)
    r = len(ell)
    trS = ell.sum()
    trS2 = (ell**2).sum()
    mu = trS / p
    plug = funcs(ell)
    rn = (Xc**2).sum(1)
    d2 = trS2 - p * mu**2
    b2 = (rn**2).sum() / N**2 - trS2 / N
    delta = float(np.clip(b2 / max(d2, 1e-300), 0, 1))
    lw = funcs(np.r_[(1 - delta) * ell + delta * mu, np.full(p - r, delta * mu)]) if delta > 0 else plug
    rho = float(np.clip(((1 - 2 / p) * trS2 + trS**2) / max((N + 1 - 2 / p) * (trS2 - trS**2 / p), 1e-300), 0, 1))
    oas = funcs(np.r_[(1 - rho) * ell + rho * mu, np.full(p - r, rho * mu)]) if rho > 0 else plug
    try:
        nls = funcs(np.maximum(nls_spectrum(ell, p, N), 1e-12))
        if not np.all(np.isfinite(nls)):
            nls = plug.copy()
    except Exception:
        nls = plug.copy()
    cv = np.zeros(2)
    hs = np.zeros(2)
    qs_ = np.zeros(2)
    for _ in range(2):
        perm = rng.permutation(n)
        A, B = X[perm[: n // 2]], X[perm[n // 2 :]]
        full, ellA = _cv_spectrum(A, B, p, center)
        cv += funcs(full) / 2
        ellB, _, _ = spectrum(B, center)
        hs += (funcs(ellA) + funcs(ellB)) / 4
        e1, _, _ = spectrum(A[: len(A) // 2], center)
        e2, _, _ = spectrum(B[: len(B) // 2], center)
        qs_ += (funcs(e1) + funcs(e2)) / 4
    hs = np.where(np.isfinite(hs), hs, plug)
    qs_ = np.where(np.isfinite(qs_), qs_, hs)
    jk = 2 * plug - hs
    rich = (8 * plug - 6 * hs + qs_) / 3
    try:
        kv = kv_spectrum(Xc)
        kvf = funcs(np.maximum(kv, 1e-12)) if kv is not None else None
    except Exception:
        kvf = None
    kv_ok = kvf is not None and np.all(np.isfinite(kvf))
    if not kv_ok:
        kvf = rich.copy()
    E = np.vstack([plug, lw, oas, nls, cv, jk, rich, kvf])
    G = Xc @ Xc.T
    Gu = np.triu(G, 1)
    m1 = np.trace(G) / (p * n)
    m2 = (Gu**2).sum() * 2 / (p * n * (n - 1))
    m3 = np.trace(Gu @ Gu @ G) / (p * comb(n, 3)) if n >= 3 else np.nan
    upr = np.log(max(p * m1**2 / max(m2, 1e-300), 1e-6)) if m2 > 0 else plug[0]
    sk = np.sign(m3) * np.log1p(abs(m3) / max(m1**3, 1e-300))
    gm = ell[:-1] / np.maximum(ell[1:], 1e-300)
    ln = ell / ell.mean()
    qs = np.log(np.quantile(ln, np.linspace(0.02, 0.98, 15)) + 1e-12)
    top = np.log(np.r_[ell[:8], np.full(max(8 - r, 0), ell[-1])][:8] / trS)
    F = np.r_[
        np.log(N),
        np.log(p),
        np.log(p / N),
        qs,
        top,
        E.ravel(),
        hs,
        qs_,
        upr,
        sk,
        delta,
        rho,
        np.log(rn.var() / rn.mean() ** 2 + 1e-9),
        np.log(gm[:3] + 1e-12) if len(gm) >= 3 else np.zeros(3),
        (X.mean(0) ** 2).sum() / max((X**2).sum() / n, 1e-300),
        float(kv_ok),
        marginal_features(X),
    ]
    return np.where(np.isfinite(F), F, 0.0), E


def feature_groups():
    """positions of each group of features in the feature vector."""
    nb = len(BANK)
    g, i = {}, 0
    for name, L in [
        ("size", 3),
        ("eigenvalue quantiles", 15),
        ("leading shares", 8),
        ("classical estimates", nb * 2),
        ("subsampling curve", 4),
        ("moment estimates", 2),
        ("shrinkage weights", 2),
        ("item norms and gaps", 4),
        ("mean and moment-method indicator", 2),
        ("marginal statistics", 6),
    ]:
        g[name] = np.arange(i, i + L)
        i += L
    return g


# ---------------------------------------- examples of the prior
# weights of the families; a closed-form population gives one example and a generator-based population several, which makes
# about 55% of the examples closed-form, 25% deep networks, 10% convolutional and 10% tabular
WEIGHTS = {
    "gauss": 0.13,
    "t5": 0.05,
    "elliptical": 0.10,
    "sparse": 0.05,
    "cluster": 0.10,
    "relu": 0.09,
    "binfactor": 0.04,
    "deepnet": 0.065,
    "conv": 0.025,
    "tabular": 0.025,
}


def sample_size(rng):
    """number of units and sample size of one example."""
    p = int(np.exp(rng.uniform(np.log(16), np.log(800))))
    n = int(np.exp(rng.uniform(np.log(20), np.log(1000))))
    return p, n


def make_examples(seed, m, vendi=False, per_population=4):
    """m examples of the mixed prior or, with vendi=True, of the prior for the Vendi score, in which every family is a
    finite population with a random offset of the mean and items of unit length. Returns the features, the bank
    estimates, the population values, nonlinear shrinkage as a comparison method and (family, n, p, number of items)
    of every example.
    """
    rng, center = np.random.default_rng(seed), not vendi
    names, w = list(WEIGHTS), np.array(list(WEIGHTS.values()))
    w = w / w.sum()
    Fs, Es, Ys, Ns, Ms = [], [], [], [], []

    def add(X, y, info):
        F, E = estimators_features(X, rng, center)
        Fs.append(F)
        Es.append(E)
        Ys.append(y)
        Ns.append(nonlinear_shrinkage(X, center))
        Ms.append(info)

    while len(Ys) < m:
        kind = names[rng.choice(len(names), p=w)]
        p, n = sample_size(rng)
        if kind in CF_KINDS and not vendi:
            X, lam = sample_closed_form(rng, p, n, kind)
            add(X, funcs(np.maximum(lam, 1e-14 * lam.max())), (kind, n, X.shape[1], 0))
            continue
        N = int(rng.choice([8000, 12000]))
        if kind in CF_KINDS:
            Xp, _ = sample_closed_form(rng, p, N, kind)
        else:
            Xp, _ = generated_population(rng, kind, p, N)
        Xp = Xp[:, Xp.std(0) > 0] if Xp.shape[1] > 2 else Xp
        if Xp.shape[1] < 4:
            continue
        if vendi:
            off = rng.standard_normal(Xp.shape[1]) * Xp.std(0) * np.exp(rng.uniform(np.log(0.01), np.log(10)))
            Xp = Xp - Xp.mean(0) + (off if rng.random() < 0.8 else 0) + (Xp.mean(0) if rng.random() < 0.3 else 0)
            Xp = Xp / np.maximum(np.linalg.norm(Xp, axis=1, keepdims=True), 1e-12)
        y = funcs(pop_truth(Xp, center))
        for _ in range(per_population):
            n = int(np.exp(rng.uniform(np.log(20), np.log(1000))))
            add(Xp[rng.choice(len(Xp), n, replace=False)], y, (kind, n, Xp.shape[1], len(Xp)))
            if len(Ys) >= m:
                break
    return np.array(Fs), np.array(Es), np.array(Ys), np.array(Ns), Ms


# ---------------------------------------- comparison methods outside the bank
def reciprocal(plug, jack, p):
    """reciprocal extrapolation of an effective number of dimensions r: 1/r is taken as linear in 1/n, and the values on
    the full sample and on the half samples give 1/r = 2/r_n - 1/r_{n/2}, with r at most p. Arguments: plug-in and
    half-sample jackknife estimates on the log scale (the jackknife contains the half-sample value), number of units.
    """
    half = 2 * np.asarray(plug, float) - np.asarray(jack, float)
    return -np.log(np.clip(2 * np.exp(-np.asarray(plug, float)) - np.exp(-half), 1 / np.asarray(p, float), 1))


def bootstrap_bc(X, rng, B=20, center=True):
    """bootstrap bias correction: twice the plug-in estimate minus the mean plug-in estimate over B bootstrap samples."""
    ell, _, _ = spectrum(X, center)
    plug = funcs(ell)
    n = len(X)
    bs = np.mean([funcs(spectrum(X[rng.integers(0, n, n)], center)[0]) for _ in range(B)], axis=0)
    return 2 * plug - bs


def sim_inversion(X, rng, iters=8, reps=2, center=True, eta=0.7):
    """simulation-based inversion: starting from nonlinear shrinkage, the population spectrum is multiplied by
    (observed / simulated sample eigenvalues)^eta in every iteration and rescaled to the trace of the sample covariance.
    """
    n, p = X.shape
    ell, _, N = spectrum(X, center)
    r = len(ell)
    tr = ell.sum()
    try:
        lam = np.sort(np.maximum(nls_spectrum_series(ell, p, N), 1e-12))[::-1]
    except Exception:
        lam = np.r_[ell, np.full(p - r, ell[-1])]
    if len(lam) < p:
        lam = np.r_[lam, np.full(p - len(lam), lam[-1])]
    lam = lam * tr / lam.sum()
    for _ in range(iters):
        sim = np.zeros(r)
        for _ in range(reps):
            Z = rng.standard_normal((n, p)) * np.sqrt(lam)
            sim += np.sort(spectrum(Z, center)[0])[::-1][:r] / reps
        lam[:r] = lam[:r] * (ell / np.maximum(sim, 1e-300)) ** eta
        lam = np.sort(np.maximum(lam, 1e-14 * lam.max()))[::-1]
        lam *= tr / lam.sum()
    return funcs(lam)
