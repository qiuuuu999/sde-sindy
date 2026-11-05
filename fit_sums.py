"""Stage 2: fit MIOSR (and STLSQ, for comparison) from saved block sums and
score term selection and coefficient error.  No simulation.

  python fit_sums.py --system double_well --tag full [--n-resamples 100] [--pool 1] [--workers 10]

A "resample" is a dataset built by summing the block sums of `pool` trajectories
drawn without replacement from the saved ones (pool=1: one trajectory per
resample, as in the paper's per-trajectory errors).  CV folds are the K time
blocks (pool=1) or the K time blocks of the pooled trajectories (pool>1,
block f of every trajectory summed).

Output: results/miosr/<tag>_<system>_fits.npz  (coefficients, k-hats, per resample)
        results/miosr/<tag>_<system>_scores.csv (one row per resample/estimator/dt)
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import glob
import sys
import time
import multiprocessing as mp

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
RESULTS = os.path.join(HERE, "results")


def load_dataset(files):
    from pipeline_sums import unpack
    zs = [unpack(np.load(f)) for f in files]
    if len(zs) == 1:
        return zs[0]
    out = dict(zs[0])
    for k in out:
        if k not in ("dts", "K", "same_dict") and not k.startswith("alpha_"):
            out[k] = sum(z[k] for z in zs)
    return out


def stlsq_fits(z, system):
    """STLSQ with the paper's thresholds on the same sums (full trajectory)."""
    from systems import SYSTEMS
    import estimators as est
    cfg = SYSTEMS[system]
    res = {}
    for li, dt in enumerate(z["dts"]):
        full = {k: z[k][li].sum(0) for k in z if np.ndim(z[k]) >= 2 and not k.startswith("alpha_")
                and k != "dts"}
        d = est.estimate_drift(full, dt, cfg.lam_drift)
        for m, a in d.items():
            res.setdefault(f"drift__{m}", []).append(a)
        acc2 = {"Rds": full["Rds_stlsq"], "Rtr": full["Rtr_stlsq"]}
        for m, b in est.estimate_diffusion(full, acc2, dt, cfg.lam_diff).items():
            res.setdefault(f"diff__{m}", []).append(b)
    return {k: np.stack(v) for k, v in res.items()}


def _work(args):
    system, files, kmax = args
    import fit_miosr
    t0 = time.time()
    z = load_dataset(files)
    mi, stats = fit_miosr.fit_all(z, kmax=kmax)
    st = stlsq_fits(z, system)
    return mi, st, stats, time.time() - t0


def score(system, fits, solver):
    """Rows: resample, estimator, dt, support class, coefficient error."""
    from systems import SYSTEMS
    from truth import true_drift, true_diffusion
    cfg = SYSTEMS[system]
    pc = cfg.drift_variants[cfg.primary]
    rows = []
    for r, f in enumerate(fits):
        for key, est in f.items():
            if not key.startswith(("drift__", "diff__")):
                continue
            target, meth = key.split("__")
            truth = (true_drift(system, cfg.drift_E[pc]) if target == "drift"
                     else true_diffusion(system, cfg.diff_E, cfg.pairs))
            ts = truth != 0
            for li, dt in enumerate(cfg.dts):
                e = est[li]
                es = e != 0
                extra = int(np.sum(es & ~ts))
                missing = int(np.sum(~es & ts))
                rows.append(dict(
                    solver=solver, resample=r, target=target, method=meth, dt=dt,
                    n_extra=extra, n_missing=missing,
                    exact=(extra == 0 and missing == 0),
                    rel_coef_err=np.linalg.norm(e - truth) / np.linalg.norm(truth),
                    sq_err=np.sum((e - truth) ** 2), sq_norm_true=np.sum(truth ** 2)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--n-resamples", type=int, default=100)
    ap.add_argument("--pool", type=int, default=1)
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(RESULTS, "sums", a.tag, a.system, "traj_*.npz")))
    rng = np.random.default_rng(a.seed)
    n = min(a.n_resamples, len(files) // a.pool)
    perm = rng.permutation(len(files))
    sets = [[files[i] for i in perm[j * a.pool:(j + 1) * a.pool]] for j in range(n)]
    print(f"{a.system}: {len(files)} trajectories saved; {n} resamples of pool={a.pool}", flush=True)

    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_work, [(a.system, s, a.kmax) for s in sets])
    wall = time.time() - t0
    mi = [r[0] for r in res]
    st = [r[1] for r in res]
    stats = pd.DataFrame([s for r in res for s in r[2]],
                         columns=["target", "method", "level", "solves", "timeouts", "secs"])
    os.makedirs(os.path.join(RESULTS, "miosr"), exist_ok=True)
    base = os.path.join(RESULTS, "miosr", f"{a.tag}_{a.system}_pool{a.pool}")
    np.savez_compressed(base + "_fits.npz",
                        **{f"miosr__{k}": np.stack([f[k] for f in mi]) for k in mi[0]},
                        **{f"stlsq__{k}": np.stack([f[k] for f in st]) for k in st[0]},
                        files=np.array([";".join(os.path.basename(x) for x in s) for s in sets]))
    df = pd.DataFrame(score(a.system, mi, "MIOSR") + score(a.system, st, "STLSQ"))
    df.to_csv(base + "_scores.csv", index=False)
    stats.to_csv(base + "_timing.csv", index=False)
    nreg = stats.shape[0]
    print(f"wall {wall:.1f}s; per-resample CPU {np.mean([r[3] for r in res]):.1f}s; "
          f"{stats.solves.sum()} MIOSR solves, {stats.timeouts.sum()} timeouts; "
          f"{1000 * stats.secs.sum() / stats.solves.sum():.1f} ms/solve; "
          f"{stats.secs.sum() / nreg:.3f} s per (estimator, dt) regression incl. CV", flush=True)
    summ = (df.groupby(["solver", "target", "method", "dt"])
              .agg(exact=("exact", "mean"), extra=("n_extra", lambda x: np.mean(x > 0)),
                   missing=("n_missing", lambda x: np.mean(x > 0)),
                   coef_err=("rel_coef_err", "median")).reset_index())
    with pd.option_context("display.max_rows", 500, "display.width", 200):
        print(summ.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
