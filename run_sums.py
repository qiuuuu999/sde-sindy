"""Stage 1 of the MIOSR rerun: simulate trajectories and save their per-block
regression sums (no raw paths).  Resumable; one npz per trajectory.

  python run_sums.py --system double_well --n-traj 1000 [--K 5] [--workers 10] [--tag full]
                     [--drift-select cv|pastis] [--log results/pastis_run.log]

Outputs:
  results/sums/<tag>/<system>/traj_XXXX.npz   block sums (see src/pipeline_sums.py)
  results/miosr_run.log                       timestamped progress
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import sys
import time
import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
RESULTS = os.path.join(HERE, "results")
LOG = os.path.join(RESULTS, "miosr_run.log")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def _work(args):
    system, traj, T, K, kmax, outdir, drift_select = args
    import copy
    from systems import SYSTEMS
    from pipeline_sums import run_trajectory_sums
    cfg = SYSTEMS[system]
    if T is not None:
        cfg = copy.copy(cfg)
        cfg.T = float(T)
    t0 = time.time()
    out, info = run_trajectory_sums(cfg, traj, K=K, kmax=kmax, drift_select=drift_select)
    path = os.path.join(outdir, f"traj_{traj:04d}.npz")
    np.savez_compressed(path + ".tmp.npz", **out)
    os.replace(path + ".tmp.npz", path)
    fit_secs = sum(v["secs"] for v in info.values())
    timeouts = sum(v["timeouts"] for v in info.values())
    return traj, time.time() - t0, fit_secs, timeouts


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--n-traj", type=int, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--T", type=float, default=None)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--drift-select", default="cv", choices=["cv", "pastis"],
                    help="k choice for the drift feeding pass 2 (cv: Oct 13; pastis: Oct 19)")
    ap.add_argument("--log", default=LOG)
    a = ap.parse_args()
    LOG = a.log

    outdir = os.path.join(RESULTS, "sums", a.tag, a.system)
    os.makedirs(outdir, exist_ok=True)
    todo = [t for t in range(a.start, a.start + a.n_traj)
            if not os.path.exists(os.path.join(outdir, f"traj_{t:04d}.npz"))]
    log(f"START sums system={a.system} tag={a.tag} n_traj={a.n_traj} T={a.T} K={a.K} "
        f"workers={a.workers} drift_select={a.drift_select} todo={len(todo)}")
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, maxtasksperchild=50) as pool:
        for done, (traj, secs, fsecs, tos) in enumerate(pool.imap_unordered(
                _work, [(a.system, t, a.T, a.K, a.kmax, outdir, a.drift_select) for t in todo]), 1):
            el = time.time() - t0
            eta = el / done * (len(todo) - done)
            if done <= 3 or done % max(1, len(todo) // 50) == 0 or done == len(todo):
                log(f"{a.system}: traj {traj} {secs:.1f}s (drift MIOSR {fsecs:.1f}s, "
                    f"timeouts {tos}); {done}/{len(todo)}; elapsed {el/60:.1f} min; ETA {eta/60:.1f} min")
    log(f"END sums system={a.system} tag={a.tag} wall={(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
