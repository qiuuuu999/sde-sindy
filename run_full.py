"""Run the reproduction for one system: per-trajectory estimates, incremental
outputs, resumable.

  python run_full.py --system vdp --n-traj 300 [--T 10] [--workers 10] [--tag pilot]

Outputs (tag defaults to 'full'):
  results/estimates/<tag>/<system>/traj_XXXX.npz   all coefficient estimates
  results/<tag>_<system>_per_traj.csv              per-trajectory relative errors (appended)
  results/run.log                                  timestamped progress
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import sys
import time
import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

RESULTS = os.path.join(HERE, "results")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(RESULTS, "run.log"), "a") as f:
        f.write(line + "\n")


def _work(args):
    system, traj, T, outdir = args
    from systems import SYSTEMS
    from pipeline import run_trajectory
    t0 = time.time()
    out = run_trajectory(SYSTEMS[system], traj, T_override=T)
    path = os.path.join(outdir, f"traj_{traj:04d}.npz")
    np.savez_compressed(path + ".tmp.npz", **out)
    os.replace(path + ".tmp.npz", path)
    return traj, time.time() - t0, path


def score_rows(system, traj, path):
    from systems import SYSTEMS
    from truth import true_drift, true_diffusion
    cfg = SYSTEMS[system]
    z = np.load(path)
    rows = []
    for key in z.files:
        parts = key.split("__")
        if parts[0] == "drift":
            var, meth = parts[1], parts[2]
            truth = true_drift(system, cfg.drift_E[cfg.drift_variants[var]])
            target = "drift"
        elif parts[0] == "diff":
            var, meth = parts[1], parts[2]
            truth = true_diffusion(system, cfg.diff_E, cfg.pairs)
            target = "diffusion"
        else:
            continue
        est = z[key]
        for li, dt in enumerate(z["dts"]):
            e = est[li]
            rows.append([traj, f"{dt:.6g}", target, var, meth,
                         f"{np.sum((e - truth) ** 2):.6e}", f"{np.sum(truth ** 2):.6e}",
                         int(np.count_nonzero(e))])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--n-traj", type=int, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--T", type=float, default=None, help="override trajectory length")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tag", default="full")
    a = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    outdir = os.path.join(RESULTS, "estimates", a.tag, a.system)
    os.makedirs(outdir, exist_ok=True)
    csv_path = os.path.join(RESULTS, f"{a.tag}_{a.system}_per_traj.csv")
    new_csv = not os.path.exists(csv_path)

    todo = [t for t in range(a.start, a.start + a.n_traj)
            if not os.path.exists(os.path.join(outdir, f"traj_{t:04d}.npz"))]
    log(f"START system={a.system} tag={a.tag} n_traj={a.n_traj} T={a.T} workers={a.workers} "
        f"todo={len(todo)} (skipping {a.n_traj - len(todo)} already done)")
    t0 = time.time()
    done = 0
    with open(csv_path, "a", newline="") as fcsv:
        w = csv.writer(fcsv)
        if new_csv:
            w.writerow(["traj", "dt", "target", "variant", "method", "sq_err", "sq_norm_true", "nnz"])
        ctx = mp.get_context("spawn")
        with ctx.Pool(a.workers, maxtasksperchild=50) as pool:
            for traj, secs, path in pool.imap_unordered(
                    _work, [(a.system, t, a.T, outdir) for t in todo]):
                done += 1
                w.writerows(score_rows(a.system, traj, path))
                fcsv.flush()
                el = time.time() - t0
                eta = el / done * (len(todo) - done)
                if done <= 3 or done % max(1, len(todo) // 50) == 0 or done == len(todo):
                    log(f"{a.system}: traj {traj} done in {secs:.1f}s; {done}/{len(todo)}; "
                        f"elapsed {el/60:.1f} min; ETA {eta/60:.1f} min")
    log(f"END system={a.system} tag={a.tag} wall={(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
