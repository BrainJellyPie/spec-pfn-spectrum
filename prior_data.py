"""Examples of the mixed prior and of the Vendi prior, read from the files of generate_prior.py. The last three files
hold the synthetic test examples and the two before them the calibration examples; no population is shared between the
three parts.
"""

import glob

import numpy as np

import specpfn_lib as S

GENERATOR_SHARE = (0.2, None)  # share of generator-based training examples for each quantity (None: all examples),
#                                        selected on the development populations by select_generator_share.py


class PriorData:
    def __init__(self, mode="mixed"):
        Z = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f"{S.WORK}/prior/{mode}_*.npz"))]
        self.F, self.E, self.Y, self.nls, self.kind, self.n, self.p = (
            np.concatenate([z[k] for z in Z]) for k in ("F", "E", "Y", "nls", "kind", "n", "p")
        )
        self.batch = np.concatenate([np.full(len(z["Y"]), i) for i, z in enumerate(Z)])
        k = len(Z)
        self.test, self.cal, self.train = (
            np.where(m)[0]
            for m in (self.batch >= k - 3, (self.batch >= k - 5) & (self.batch < k - 3), self.batch < k - 5)
        )
        self.closed_form = np.isin(self.kind, S.CF_KINDS)

    def rows(self, share=None):
        """training rows: all closed-form examples and a random part of the generator-based ones with the given share."""
        if share is None:
            return self.train
        c, g = self.train[self.closed_form[self.train]], self.train[~self.closed_form[self.train]]
        k = min(int(round(share / (1 - share) * len(c))), len(g))
        return np.sort(np.r_[c, np.random.default_rng(12345).choice(g, k, replace=False)])
