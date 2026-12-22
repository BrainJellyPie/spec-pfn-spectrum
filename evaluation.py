"""Estimate tables, error measures and groups of populations shared by the evaluation scripts."""

import json

import numpy as np
import pandas as pd

import specpfn_lib as S

SP = "Spec-PFN"
CLASSICAL = [
    "Plug-in",
    "Ledoit-Wolf",
    "OAS",
    "Nonlinear shrinkage",
    "Cross-validated PCA",
    "Half-sample jackknife",
    "Richardson extrapolation",
    "Reciprocal extrapolation",
    "Kong-Valiant",
    "Bootstrap bias correction",
    "Simulation-based inversion",
]
METHODS = [SP] + CLASSICAL
SIZES = (50, 100, 200, 400)
BANDS = [
    (0.05, 0.2, "1.05-1.22"),
    (0.2, 0.5, "1.22-1.65"),
    (0.5, 99, ">1.65"),
    (0.05, 99, "all"),
]  # log ratio of two population values
SOURCES = {
    "fashion": "Fashion-MNIST",
    "mnist": "MNIST",
    "covtype": "covertype",
    "letter": "letter",
    "ResNet": "ResNet-18",
    "MiniLM": "MiniLM",
    "GloVe": "GloVe",
    "Gutenberg PPMI": "co-occurrence vectors",
    "word2vec": "word2vec",
    "fastText": "fastText",
}


def rmse(e):
    return float(np.sqrt(np.mean(np.asarray(e) ** 2)))


def source_group(name):
    """data set, encoder or type of word vector on which one of the 32 populations is based."""
    return next(v for k, v in SOURCES.items() if name.startswith(k))


def load(group, extended=False, core=True):
    """estimates of a group of populations on samples of 50 to 400 items; with extended=True, Spec-PFN and its intervals
    come from the models trained on the extended prior and the column "original models" holds the other estimate.
    """
    D = pd.read_csv(f"{S.RESULTS}/{group}_estimates.csv.gz")
    if core:
        D = D[D.grid == "core"]
    if extended:
        keys = ["pop", "n", "rep", "functional"]
        X = pd.read_csv(f"{S.RESULTS}/extended_{group}.csv.gz")[keys + [SP, "hw0.9"]]
        D = D.drop(columns="hw0.9").rename(columns={SP: "original models"}).merge(X, on=keys)
    return D.reset_index(drop=True)


def bootstrap_counts(rng, groups, repeats=4000):
    """how often each group is chosen in every bootstrap resample of the groups."""
    return np.stack([np.bincount(rng.integers(0, groups, groups), minlength=groups) for _ in range(repeats)])


def by_sample(d, column, pops):
    """values of one column as an array population x size x sample."""
    P = d.pivot_table(index="pop", columns=["n", "rep"], values=column, sort=True).loc[pops]
    return np.stack([P[n].values for n in SIZES], 1)


def save(name, result):
    json.dump(result, open(f"{S.RESULTS}/{name}.json", "w"), indent=1)
