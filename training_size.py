"""Accuracy of the log effective rank against the number of training examples, for three random subsets of every size.
Output: <work>/models/training_size.pkl (models) and training_size.json (RMSE on the synthetic test examples)"""

import json
import pickle

import numpy as np

import specpfn_lib as S
from prior_data import GENERATOR_SHARE, PriorData
from specpfn_model import TREES_SMALL, ModelSpec, most_accurate

D = PriorData()
train, te, models, result = D.rows(GENERATOR_SHARE[0]), D.test, {}, {}
for m in (1000, 2000, 4000, 8000, 16000, len(train)):
    for s in range(3):
        rows = np.sort(np.random.default_rng([m, s]).choice(train, m, replace=False)) if m < len(train) else train
        spec = ModelSpec("size", 0, most_accurate(D.E[rows][:, :, 0], D.Y[rows, 0])).fit(
            D.F[rows], D.E[rows], D.Y[rows, 0], TREES_SMALL, (200 + s,)
        )
        e = spec.predict(D.F[te], D.E[te]) - D.Y[te, 0]
        models[f"{m}|{s}"], result[f"{m}|{s}"] = spec, dict(
            examples=int(m), subset=s, rmse=float(np.sqrt((e**2).mean()))
        )
        print(f"{m} examples, subset {s}: synthetic RMSE {result[f'{m}|{s}']['rmse']:.4f}")
pickle.dump(models, open(S.WORK + "/models/training_size.pkl", "wb"))
json.dump(result, open(S.WORK + "/models/training_size.json", "w"), indent=1)
