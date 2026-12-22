"""Share of generator-based examples (deep networks, convolutional features, tables) in the training set of the
mixed-prior model, selected for each quantity by the RMSE on the development populations; two models per share.
Output: <work>/models/generator_share.json
"""

import json
import os

import numpy as np

import specpfn_lib as S
from prior_data import PriorData
from specpfn_model import TREES_SMALL, ModelSpec, most_accurate

D = PriorData()
cf, gen = D.train[D.closed_form[D.train]], D.train[~D.closed_form[D.train]]
z, man = np.load(S.WORK + "/features/real.npz", allow_pickle=True), S.manifest()
core, real = z["grid"] == "core", {"dev": [], "test": []}
for name, info in sorted(man.items()):
    k = core & (z["pop"] == name)
    real[info["set"]].append((z["F"][k], z["E"][k], z["truth"][k][0]))
result = {}
for share in (0.0, 0.1, 0.2, 0.3, len(gen) / len(D.train)):
    for seed in (0, 1):
        rng = np.random.default_rng([int(share * 1000), seed])
        k = min(int(round(share / (1 - share) * len(cf))), len(gen))
        rows = np.sort(np.r_[cf, rng.choice(gen, k, replace=False)])
        r = dict(share=float(share), examples=int(len(rows)))
        for j, fn in enumerate(S.FUN):
            spec = ModelSpec("share", j, most_accurate(D.E[rows][:, :, j], D.Y[rows, j])).fit(
                D.F[rows], D.E[rows], D.Y[rows, j], TREES_SMALL, (seed,)
            )
            for part in real:
                r[f"{fn}|{part}"] = float(
                    np.sqrt(np.mean([np.mean((spec.predict(F, E) - t[j]) ** 2) for F, E, t in real[part]]))
                )
        result[f"{share:.3f}|{seed}"] = r
shares = sorted({r["share"] for r in result.values()})
selected = {}
for fn in S.FUN:
    score = {s: float(np.mean([r[fn + "|dev"] for r in result.values() if r["share"] == s])) for s in shares}
    selected[fn] = min(score, key=score.get)
    print(
        fn,
        "RMSE on the development populations by share",
        {f"{s:.2f}": round(v, 4) for s, v in score.items()},
        "selected",
        round(selected[fn], 2),
    )
os.makedirs(S.WORK + "/models", exist_ok=True)
json.dump(dict(models=result, selected=selected), open(S.WORK + "/models/generator_share.json", "w"), indent=1)
