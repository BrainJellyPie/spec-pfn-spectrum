"""Stage 1: generate synthetic training tasks in batches of 1000 (one .npz per seed; existing batches are skipped,
so several worker processes can share a seed list).  usage: python s1_generate_prior.py MODE SEED0 SEED1
MODE = main (centred covariance, mixed prior) | vendi (unit-norm rows, uncentred second moment)."""
import os, sys, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import specpfn_lib as S

mode, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
OUT = os.environ.get("SPEC_WORKDIR", "work") + "/prior"
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
for seed in range(s0, s1):
    fn = f"{OUT}/{mode}_{seed:04d}.npz"
    if os.path.exists(fn) or os.path.exists(fn + ".lock"):
        continue
    open(fn + ".lock", "w").close()
    base = 500000 if mode == "main" else 900000
    F, E, Y, M = S.make_tasks(base + seed, 1000, center=(mode == "main"), vendi=(mode == "vendi"), tasks_per_pop=4)
    np.savez(fn, F=F, E=E, Y=Y, kind=np.array([m[0] for m in M]), n=np.array([m[1] for m in M]),
             p=np.array([m[2] for m in M]), Npop=np.array([m[3] for m in M]))
    os.remove(fn + ".lock")
    print(f"{mode} seed {seed} done {time.time() - t0:.0f}s", flush=True)
