"""Correction model of Spec-PFN: the anchor, which is the median of three classical estimates, plus a learned correction,
with an optional scale model for conformal intervals. One class describes the mixed-prior model, the Vendi model and
the models with one component removed or changed.
"""

import numpy as np

import specpfn_lib as S

GROUPS = S.feature_groups()
TREES = dict(
    n_estimators=2500,
    learning_rate=0.02,
    num_leaves=63,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.6,
    reg_lambda=1.0,
    verbose=-1,
    n_jobs=1,
)
TREES_SMALL = dict(TREES, n_estimators=1000, learning_rate=0.05)  # component analyses and cross-validation
TREES_SCALE = dict(TREES_SMALL, n_estimators=600, learning_rate=0.03, num_leaves=31)
LEVELS = (0.5, 0.68, 0.8, 0.9, 0.95)


def estimate_columns(estimators):
    """positions of the estimates of the given bank estimators in the feature vector."""
    first = GROUPS["classical estimates"][0]
    return [first + 2 * k + j for k in estimators for j in range(2)]


def with_reciprocal(F, E):
    """bank estimates E (examples x estimators x quantities) with reciprocal extrapolation appended as a further
    estimator.
    """
    F = np.atleast_2d(F)
    E = E[None] if E.ndim == 2 else E
    jack = S.BANK.index("Half-sample jackknife")
    r = [S.reciprocal(E[:, 0, j], E[:, jack, j], np.exp(F[:, 1])) for j in range(E.shape[2])]
    return np.concatenate([E, np.stack(r, 1)[:, None, :]], 1)


def most_accurate(E, y, keep=None):
    """the three estimators with the lowest RMSE; E holds the estimates of one quantity (examples x estimators)."""
    keep = list(range(E.shape[1]) if keep is None else keep)
    return [keep[i] for i in np.argsort(((E[:, keep] - y[:, None]) ** 2).mean(0))[:3]]


def quantile(scores, level):
    """conformal quantile of the calibration scores."""
    s = np.sort(np.asarray(scores))
    return float(s[min(int(np.ceil((len(s) + 1) * level)), len(s)) - 1])


class ModelSpec:
    def __init__(self, name, j, cen, feat_keep=None, bank_keep=None, use_anchor=True, reciprocal=False):
        self.name, self.j = name, j
        self.cen = cen  # estimators of the anchor
        self.feat_keep = feat_keep  # positions of the features used (None: all)
        self.reciprocal = reciprocal  # reciprocal extrapolation as a ninth estimate
        self.bank_keep = bank_keep if bank_keep is not None else list(range(len(S.BANK) + reciprocal))
        self.use_anchor = use_anchor
        self.models, self.scaler, self.scale_model, self.q = None, None, None, {}

    def design(self, F, E):
        """inputs of the correction model and the anchor."""
        F = np.atleast_2d(F)
        E = E[None] if E.ndim == 2 else E
        if getattr(self, "reciprocal", False):
            E = with_reciprocal(F, E)
        Fk = F if self.feat_keep is None else F[:, self.feat_keep]
        if not self.use_anchor:
            return Fk, np.zeros(len(F))
        m = np.median(E[:, self.cen, self.j], axis=1)
        return np.c_[Fk, E[:, self.bank_keep, self.j] - m[:, None], m], m

    def fit(self, F, E, y, params, seeds=(0,)):
        from lightgbm import LGBMRegressor

        X, m = self.design(F, E)
        self.models = [LGBMRegressor(**dict(params, random_state=s)).fit(X, y - m) for s in seeds]
        return self

    def predict(self, F, E):
        X, m = self.design(F, E)
        if self.scaler is not None:
            X = (X - self.scaler[0]) / self.scaler[1]
        return m + np.mean([g.predict(X) for g in self.models], axis=0)

    def half_width(self, F, E, level):
        """half-width of the conformal interval: quantile times the error predicted by the scale model."""
        return self.q[level] * np.exp(self.scale_model.predict(self.design(F, E)[0]))

    def interval(self, F, E, level):
        a, h = self.predict(F, E), self.half_width(F, E, level)
        return a - h, a + h


def closed_form_estimate(models, F, E, reciprocal=False):
    """estimates of both quantities by the closed-form model; models holds (regressor, estimators of the anchor) per
    quantity.
    """
    F = np.atleast_2d(F)
    E = with_reciprocal(F, E) if reciprocal else (E[None] if E.ndim == 2 else E)
    out = []
    for j, (g, cen) in enumerate(models):
        m = np.median(E[:, cen, j], axis=1)
        out.append(m + g.predict(np.c_[F, E[:, :, j] - m[:, None], m]))
    return np.stack(out, 1)
