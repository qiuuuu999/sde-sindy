"""Stage 2 (Oct 19): MIOSR best-subset path + PASTIS choice of k, from saved
block sums.  No cross-validation, no STLSQ, no simulation.

  python fit_pastis_sums.py --system vdp --tag pastis [--n-resamples 100] [--stop full|ic]

Resamples are drawn exactly as in fit_sums.py (same seed -> same trajectories).
For every resample, estimator, dt and column the path k = 0..kmax is saved, so
any rule can be re-applied later (src/pastis.py: criteria).

Outputs (prefix = <system> for tag "pastis", else <tag>_<system>):
  results/pastis/<prefix>_paths.npz    paths (coef, Q, status, secs, s2, ysq, N), k_hat of every rule
  results/pastis/<prefix>_scores.csv   one row per criterion / resample / estimator / dt
  results/pastis/<prefix>_timing.csv   solves and seconds per regression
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
LOG = os.path.join(RESULTS, "pastis_run.log")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def prefix(tag, system):
    return system if tag == "pastis" else f"{tag}_{system}"


def _work(args):
    global LOG
    system, r, files, kmax, timeout, stop, LOG = args
    from fit_sums import load_dataset
    import fit_pastis
    t0 = time.time()
    z = load_dataset(files)
    res, stats = fit_pastis.fit_all(z, tag="pastis", kmax=kmax, timeout=timeout, stop=stop,
                                    log=lambda m: log(f"{system} resample {r}: {m}"))
    return res, stats, time.time() - t0


def criterion_fits(res, crit):
    """{'drift__FD1': (L, p, ncol), ...} with each column at k_hat of `crit`."""
    out = {}
    for key in [k for k in res if k.startswith("path_coef__")]:
        base = key[len("path_coef__"):]
        coef = res[key]                                   # (L, ncol, Kp, p)
        kh = res[f"k_{base}__{crit}"]                     # (L, ncol)
        L, ncol = kh.shape
        out[base] = np.stack([np.stack([coef[li, c, kh[li, c]] for c in range(ncol)], axis=1)
                              for li in range(L)])
    return out


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--tag", default="pastis")
    ap.add_argument("--n-resamples", type=int, default=100)
    ap.add_argument("--pool", type=int, default=1)
    ap.add_argument("--kmax", type=int, default=12)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--stop", default="full", choices=["full", "ic", "pastis"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--log", default=LOG)
    a = ap.parse_args()
    LOG = a.log
    import pastis
    from fit_sums import score

    files = sorted(glob.glob(os.path.join(RESULTS, "sums", a.tag, a.system, "traj_*.npz")))
    rng = np.random.default_rng(a.seed)
    n = min(a.n_resamples, len(files) // a.pool)
    perm = rng.permutation(len(files))
    sets = [[files[i] for i in perm[j * a.pool:(j + 1) * a.pool]] for j in range(n)]
    log(f"START fit_pastis system={a.system} tag={a.tag} files={len(files)} resamples={n} "
        f"pool={a.pool} kmax={a.kmax} timeout={a.timeout} stop={a.stop}")

    t0 = time.time()
    out = []
    with mp.get_context("spawn").Pool(a.workers) as pool:
        it = pool.imap(_work, [(a.system, r, s, a.kmax, a.timeout, a.stop, LOG)
                               for r, s in enumerate(sets)])
        for done, x in enumerate(it, 1):
            out.append(x)
            el = time.time() - t0
            if done <= 2 or done % 10 == 0 or done == n:
                log(f"{a.system}: resample {done}/{n} done; elapsed {el/60:.1f} min; "
                    f"ETA {el/done*(n-done)/60:.1f} min")
    wall = time.time() - t0
    res = [x[0] for x in out]

    # pad paths to a common length across resamples, then stack
    keys = res[0].keys()
    saved = {}
    for k in keys:
        arrs = [r_[k] for r_ in res]
        if k.startswith("path_") and arrs[0].ndim >= 3:
            Kp = max(x.shape[2] for x in arrs)
            fill = np.nan if k.startswith("path_Q") else 0
            arrs = [np.concatenate([x, np.full(x.shape[:2] + (Kp - x.shape[2],) + x.shape[3:],
                                               fill, dtype=x.dtype)], axis=2) for x in arrs]
        saved[k] = np.stack(arrs)
    os.makedirs(os.path.join(RESULTS, "pastis"), exist_ok=True)
    base = os.path.join(RESULTS, "pastis", prefix(a.tag, a.system))
    np.savez_compressed(base + "_paths.npz", **saved, dts=np.array(load_dts(files[0])),
                        files=np.array([";".join(os.path.basename(x) for x in s) for s in sets]),
                        stop=np.array(a.stop), kmax=np.array(a.kmax))
    rows = []
    for crit in pastis.CRITERIA:
        if any((res[0][k] < 0).any() for k in res[0] if k.startswith("k_") and k.endswith(f"__{crit}")):
            continue                       # not available (PASTIS_rob without variance Grams)
        rows += score(a.system, [criterion_fits(r_, crit) for r_ in res], crit)
    df = pd.DataFrame(rows).rename(columns={"solver": "criterion"})
    df.to_csv(base + "_scores.csv", index=False)
    stats = pd.DataFrame([s + (r,) for r, x in enumerate(out) for s in x[1]],
                         columns=["target", "method", "level", "solves", "timeouts", "secs",
                                  "resample"])
    stats.to_csv(base + "_timing.csv", index=False)
    log(f"END fit_pastis system={a.system}: wall {wall:.1f}s; per-resample CPU "
        f"{np.mean([x[2] for x in out]):.1f}s; {stats.solves.sum()} MIOSR solves, "
        f"{stats.timeouts.sum()} timeouts; {stats.secs.sum() / max(1, len(stats)):.3f} s per "
        f"(estimator, dt) regression")
    summ = (df[df.criterion == "PASTIS"].groupby(["target", "method", "dt"])
              .agg(exact=("exact", "mean"), extra=("n_extra", lambda x: np.mean(x > 0)),
                   missing=("n_missing", lambda x: np.mean(x > 0)),
                   coef_err=("rel_coef_err", "median")).reset_index())
    with pd.option_context("display.max_rows", 500, "display.width", 200):
        print(summ.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


def load_dts(f):
    return np.load(f)["dts"]


if __name__ == "__main__":
    main()
