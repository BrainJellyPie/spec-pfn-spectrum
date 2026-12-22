"""First two samples of every real population and size for quest_inversion.R, as binary files (items x units, column by
column, 64-bit). Output: <work>/quest/index.csv and <work>/quest/x_<population>_<n>_<sample>.bin
"""

import os

import numpy as np

import specpfn_lib as S

OUT = S.WORK + "/quest"
os.makedirs(OUT, exist_ok=True)
with open(OUT + "/index.csv", "w") as index:
    index.write("i,pop,n,rep,p\n")
    for i, (name, info) in enumerate(sorted(S.manifest().items())):
        X = np.load(f"{S.WORK}/pops/{info['file']}", mmap_mode="r")
        for n in (50, 100, 200, 400):
            for k in range(2):
                sample = np.asarray(
                    X[S.stream(name, n, k).choice(len(X), n, replace=False)], np.float64
                )  # as in sample_features.py
                sample.T.astype("<f8").tofile(f"{OUT}/x_{i:02d}_{n}_{k}.bin")
                index.write(f'{i},"{name}",{n},{k},{X.shape[1]}\n')
