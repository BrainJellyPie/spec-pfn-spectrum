"""Variants of the mixed-prior model compared on the development and test populations: training examples restricted to
the sizes of the real samples, smaller trees, and a second model trained on closed-form examples only in place of the
closed-form model. Output: results/model_variants.json
"""

import numpy as np

import specpfn_lib as S
from evaluation import SP, load, save
from prior_data import GENERATOR_SHARE, PriorData
from specpfn_model import TREES_SMALL, ModelSpec, most_accurate

D, C, OUT = PriorData(), load("real"), {}
z = np.load(S.WORK + "/features/real.npz", allow_pickle=True)
core = z["grid"] == "core"
F, E = z["F"][core], z["E"][core]
MIXED, CLOSED = "Spec-PFN (mixed-prior model)", "Spec-PFN (closed-form model)"
SMALL_TREES = dict(TREES_SMALL, num_leaves=31, learning_rate=0.03, n_estimators=1500)


def error(d, estimate):
    """RMSE on the development and test populations."""
    e = (estimate - d.truth) ** 2
    return {part: float(np.sqrt(e[d.set == part].groupby(d["pop"]).mean().mean())) for part in ("dev", "test")}


def predict(rows, j, params, seeds):
    """mean estimate of single models with different seeds."""
    spec = ModelSpec("variant", j, most_accurate(D.E[rows][:, :, j], D.Y[rows, j]))
    return [spec.fit(D.F[rows], D.E[rows], D.Y[rows, j], params, (s,)).predict(F, E) for s in seeds]


for j, fn in enumerate(S.FUN):
    d, rows, r = C[C.functional == fn].reset_index(drop=True), D.rows(GENERATOR_SHARE[j]), {}
    assert (d["pop"].values == z["pop"][core]).all() and (d.n.values == z["n"][core]).all()
    within = lambda rows, low, n, p: rows[(D.n[rows] >= low) & (D.n[rows] <= n) & (D.p[rows] >= low) & (D.p[rows] <= p)]
    limited, closed = within(rows, 0, 500, 520), D.train[D.closed_form[D.train]]
    for name, a, params in (
        ("reference", rows, TREES_SMALL),
        ("restricted sizes", limited, TREES_SMALL),
        ("31 leaves", rows, SMALL_TREES),
        ("restricted sizes and 31 leaves", limited, SMALL_TREES),
    ):
        errors = [error(d, v) for v in predict(a, j, params, (0, 1))]
        r[name] = dict({part: float(np.mean([e[part] for e in errors])) for part in ("dev", "test")}, examples=len(a))
    for name, a in (
        ("closed-form examples of all sizes", closed),
        ("closed-form examples of restricted sizes", within(closed, 30, 500, 400)),
    ):
        v = predict(a, j, TREES_SMALL, (0,))[0]
        r[name], r[name + ", averaged with the mixed-prior model"] = dict(error(d, v), examples=len(a)), error(
            d, (v + d[MIXED]) / 2
        )
    r.update(
        {
            "mixed-prior model": error(d, d[MIXED]),
            "closed-form model": error(d, d[CLOSED]),
            "average of both models": error(d, d[SP]),
        }
    )
    OUT[fn] = r
    for name, e in r.items():
        print(f"{fn}: {name:75s} development {e['dev']:.4f}  test {e['test']:.4f}")
save("model_variants", OUT)
