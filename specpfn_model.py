"""Spec-PFN model wrapper: anchor (median of selected bank estimators) + learned correction, optional conformal interval.
A ModelSpec describes one variant (main model or an ablation) so that the same code applies it to synthetic and real data."""
import numpy as np
import specpfn_lib as S

NB = len(S.BANK)
GROUPS = S.feature_groups()


def bank_cols(bank_idx, j):
    """columns of the raw feature vector that hold bank estimates of functional j for the bank estimators bank_idx."""
    base = GROUPS["estimator bank"][0]
    return [base + k * 2 + jj for k in bank_idx for jj in range(2)]


class ModelSpec:
    def __init__(self, name, j, models, cen=None, feat_keep=None, bank_keep=None, use_anchor=True, kind="lgbm", scaler=None):
        self.name, self.j, self.models, self.cen = name, j, models, cen
        self.feat_keep = feat_keep            # indices of raw features kept (None = all)
        self.bank_keep = bank_keep if bank_keep is not None else list(range(NB))
        self.use_anchor, self.kind, self.scaler = use_anchor, kind, scaler
        self.scale_model = None
        self.q = {}

    def design(self, F, E):
        F = np.atleast_2d(F)
        E = E[None] if E.ndim == 2 else E
        Fk = F if self.feat_keep is None else F[:, self.feat_keep]
        if not self.use_anchor:
            return Fk, np.zeros(len(F))
        Ej = E[:, self.bank_keep, self.j]
        m = np.median(E[:, self.cen, self.j], axis=1)
        return np.c_[Fk, Ej - m[:, None], m], m

    def predict(self, F, E):
        X, m = self.design(F, E)
        if self.scaler is not None:
            X = (X - self.scaler[0]) / self.scaler[1]
        return m + np.mean([mod.predict(X) for mod in self.models], axis=0)

    def interval(self, F, E, level, cal="all"):
        """split-conformal interval with a learned residual scale (normalised nonconformity score).
        cal="all": quantile of scores on all calibration tasks; cal="fp": on finite-population calibration tasks only."""
        X, m = self.design(F, E)
        pred = m + np.mean([mod.predict(X) for mod in self.models], axis=0)
        s = np.exp(self.scale_model.predict(X))
        q = self.q[level] if cal == "all" else self.q_fp[level]
        return pred - q * s, pred + q * s
