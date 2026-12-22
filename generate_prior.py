"""Synthetic prior: files of 1,000 examples with their features, classical estimates and population values.
usage: python generate_prior.py mixed|vendi FIRST LAST        (one file for each number from FIRST to LAST - 1)
Output: <work>/prior/<mode>_<number>.npz"""

import os
import sys

import numpy as np

import specpfn_lib as S

mode, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
os.makedirs(S.WORK + "/prior", exist_ok=True)
for number in range(first, last):
    F, E, Y, nls, M = S.make_examples({"mixed": 500000, "vendi": 900000}[mode] + number, 1000, vendi=mode == "vendi")
    kind, n, p, items = zip(*M)
    np.savez(
        f"{S.WORK}/prior/{mode}_{number:04d}.npz",
        F=F,
        E=E,
        Y=Y,
        nls=nls,
        kind=np.array(kind),
        n=np.array(n),
        p=np.array(p),
        items=np.array(items),
    )
