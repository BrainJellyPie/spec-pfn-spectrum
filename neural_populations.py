"""Two-photon recordings of mouse primary visual cortex during natural images (https://doi.org/10.5281/zenodo.18156776).
Single image presentations are the items, and 500 randomly chosen neurons, each scaled to unit variance, are the
units. Output: <work>/pops_neural
"""

import glob

import h5py
import numpy as np

from source_data import DATA, PopulationFolder

pops = PopulationFolder("pops_neural")
for i, file in enumerate(sorted(glob.glob(DATA + "/neural/*.h5"))):
    with h5py.File(file, "r") as h:
        X = np.asarray(h["responses"], np.float64)
    X = X[:, X.std(0) > 0]
    X = X[:, np.sort(np.random.default_rng([i, 500]).choice(X.shape[1], 500, replace=False))]
    pops.add(f"Mouse V1 recording {i + 1}", X / X.std(0), set="test", modality="neural recording")
