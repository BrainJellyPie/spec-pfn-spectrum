"""Examples that extend the prior to wide and noisy populations; sample sizes log-uniform between 20 and 600.
usage: python extended_prior.py mixed|closed_form FIRST LAST EXAMPLES      (one file for each number from FIRST to LAST - 1)
  mixed         inputs of the mixed-prior model: closed-form populations and deep networks with 800 to 2,560 units, concatenated layers of
                deep networks, and signals with private noise with 200 to 2,560 units
  closed_form   inputs of the closed-form model for closed-form populations with 400 to 2,560 units
Output: <work>/prior/extended_<mode>_<number>.npz
"""

import sys

import numpy as np

import closedform_prior as CF
import specpfn_lib as S

logu = lambda rng, a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))


def concat_blocks(rng, p, N):
    """outputs of two to four consecutive residual layers, each normalized for every item, side by side."""
    k = int(rng.integers(2, 5))
    w = p // k
    h, _ = S.latent_inputs(rng, N)
    h = h @ S.structured_weight(rng, h.shape[1], w)
    f, out = [S._gelu, np.tanh, lambda z: np.maximum(z, 0)][int(rng.integers(3))], []
    for _ in range(k):
        pre = h @ S.structured_weight(rng, w, w) + rng.standard_normal(w) * 0.2
        h = h + rng.uniform(0.2, 1.0) * f(pre)
        out.append((h - h.mean(1, keepdims=True)) / (h.std(1, keepdims=True) + 1e-6))
    return np.concatenate(out, 1)


def noisy(rng, p, N):
    """a shared low-dimensional signal plus independent noise in every unit; units scaled to unit variance."""
    if rng.random() < 0.5:
        sig, _ = S.deepnet_population(rng, p, N)
    else:
        k = int(logu(rng, 5, 300))
        s = np.arange(1, k + 1) ** (-rng.uniform(0.2, 1.5) / 2)
        sig = (rng.standard_normal((N, k)) * s) @ rng.standard_normal((k, p))
    sig = (sig - sig.mean(0)) / (sig.std(0) + 1e-9)
    t = int(rng.integers(4))
    e = [
        lambda: rng.standard_normal((N, p)),
        lambda: rng.standard_t(5, (N, p)),
        lambda: rng.standard_gamma(0.5, (N, p)),
        lambda: rng.standard_exponential((N, p)),
    ][t]()
    e = (e - e.mean(0)) / e.std(0)
    share = np.clip(rng.beta(1, 3, p) if rng.random() < 0.7 else np.full(p, logu(rng, 0.02, 0.6)), 0.005, 0.95)
    X = sig * np.sqrt(share) + e * np.sqrt(1 - share)
    return X / X.std(0)


def mixed_examples(rng, m):
    F, E, Y, M = [], [], [], []
    while len(Y) < m:
        kind = ["cf", "deepnet", "concat", "noisy"][rng.choice(4, p=[0.62, 0.11, 0.11, 0.16])]
        p = int(logu(rng, 200 if kind == "noisy" else 800, 2560))
        if kind == "cf":
            k = S.CF_KINDS[int(rng.integers(len(S.CF_KINDS)))]
            n = int(logu(rng, 20, 600))
            X, lam = S.sample_closed_form(rng, p, n, k)
            f, e = S.estimators_features(X, rng)
            F.append(f)
            E.append(e)
            Y.append(S.funcs(np.maximum(lam, 1e-14 * lam.max())))
            M.append((k, n, p))
            continue
        P = {
            "deepnet": lambda: S.deepnet_population(rng, p, 6000)[0],
            "concat": lambda: concat_blocks(rng, p, 6000),
            "noisy": lambda: noisy(rng, p, 6000),
        }[kind]()
        P = P[:, P.std(0) > 0]
        y = S.funcs(S.pop_truth(P))
        for _ in range(4):
            n = int(logu(rng, 20, 600))
            f, e = S.estimators_features(P[rng.choice(len(P), n, replace=False)], rng)
            F.append(f)
            E.append(e)
            Y.append(y)
            M.append((kind, n, P.shape[1]))
    return np.array(F), np.array(E), np.array(Y), M


def closed_form_examples(rng, m):
    F, E, Y, M = [], [], [], []
    for _ in range(m):
        p, n = int(logu(rng, 400, 2560)), int(logu(rng, 20, 600))
        X, lam, kind = CF.sample_population(rng, p, n)
        f, e = CF.estimators_features(X, rng)
        F.append(f)
        E.append(e)
        Y.append(CF.funcs(lam, p))
        M.append((kind, n, p))
    return np.array(F), np.array(E), np.array(Y), M


if __name__ == "__main__":
    mode, first, last, m = sys.argv[1], *map(int, sys.argv[2:5])
    make, code = {"mixed": (mixed_examples, 1), "closed_form": (closed_form_examples, 2)}[mode]
    for number in range(first, last):
        F, E, Y, M = make(np.random.default_rng([15, code, number]), m)
        kind, n, p = zip(*M)
        np.savez(
            f"{S.WORK}/prior/extended_{mode}_{number:04d}.npz",
            F=F,
            E=E,
            Y=Y,
            kind=np.array(kind),
            n=np.array(n),
            p=np.array(p),
        )
