"""Weak-form (spatial test function) runs, Oct 24 2026.  See
results/weakform/WEAKFORM_DESIGN.md and src/weakform.py.

  python run_weakform.py --system double_well --mode fit  [--variant main] [--n-resamples 100]
                         [--levels 0,3,7] [--workers 10] [--log logs/weakform_run.log]
  python run_weakform.py --system vdp --mode rows --trajs 0-999     (pooled checks: rows only)

Trajectories are regenerated from the saved seeds (same Euler-Maruyama paths as
the strong form).  Resample r is trajectory perm[r] with perm =
default_rng(0).permutation(1000), as in fit_pastis_sums.py.

Outputs (one file per trajectory and dt, written as soon as that dt is done):
  fit : results/weakform/<variant>/<system>/traj_XXXX_LYY.npz   paths, rules, rows, timings
  rows: results/weakform/rows/<system>/traj_XXXX_LYY.npz        rows only (full-library pooled fits)
  results/weakform/grid_<variant>_<system>.json                 the test functions
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
import time
import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
RES = os.environ.get("WF_RES", os.path.join(HERE, "results", "weakform"))
LOG = os.path.join(HERE, "logs", "weakform_run.log")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def resample_trajs(n):
    return [int(t) for t in np.random.default_rng(0).permutation(1000)[:n]]


def get_grid(system, variant):
    import weakform as wf
    path = os.path.join(RES, f"grid_{variant}_{system}.json")
    if os.path.exists(path):
        with open(path) as f:
            return wf.Grid.from_dict(json.load(f)["grid"])
    g, info = wf.make_grid(system, variant)
    with open(path + ".tmp", "w") as f:
        json.dump({"grid": g.to_dict(), "info": info,
                   "spec": wf.GRID_SPECS[variant][system], "prune": wf.PRUNE[system]}, f)
    os.replace(path + ".tmp", path)
    return g


def pack_level(R, res, stats, tm, cfg):
    """Flatten one level's output into npz-able arrays."""
    import weakform as wf
    out = {}
    for k, v in R.items():
        if k.startswith(("Cd_", "Cq_", "Ch_")):
            continue                                   # covariance Grams: large, not needed later
        out[f"rows__{k}"] = np.asarray(v)
    groups = {}
    for (target, meth, c), P in res.items():
        groups.setdefault((target, meth), {})[c] = P
    for (target, meth), cols in groups.items():
        base = f"{target}__{meth}"
        ncol = len(cols)
        Kp = max(len(P["Q"]) for P in cols.values())
        p = cols[0]["coef"].shape[1]
        coef = np.zeros((ncol, Kp, p))
        Q = np.full((ncol, Kp), np.nan)
        W = {r: np.full((ncol, Kp), np.nan) for r in ("PASTIS_h", "PASTIS_w")}
        st = np.zeros((ncol, Kp), np.int16)
        sec = np.zeros((ncol, Kp))
        for c, P in cols.items():
            n = len(P["Q"])
            coef[c, :n], Q[c, :n], st[c, :n], sec[c, :n] = P["coef"], P["Q"], P["status"], P["secs"]
            for r in W:
                if r in P["W"]:
                    W[r][c, :n] = P["W"][r]
        out[f"coef__{base}"], out[f"Q__{base}"] = coef, Q
        out[f"status__{base}"], out[f"secs__{base}"] = st, sec
        for r in W:
            out[f"W_{r}__{base}"] = W[r]
        for f in ("s2", "s2_h", "rss_full", "rank", "kmax_used", "k_last", "Wraw_full_w", "hit_cap"):
            out[f"{f}__{base}"] = np.array([cols[c][f] for c in range(ncol)], float)
        for r in wf.RULES:
            out[f"k__{base}__{r}"] = np.array([cols[c]["crit"][r] for c in range(ncol)])
        for r in ("PASTIS_h", "PASTIS_w"):
            out[f"jitter_{r}__{base}"] = np.array([cols[c]["jitter"].get(r, np.nan)
                                                   for c in range(ncol)])
    out["stats"] = np.array([(s[2], s[3], s[4]) for s in stats], float).reshape(-1, 3)
    out["stats_keys"] = np.array([f"{s[0]}__{s[1]}" for s in stats])
    out["timing_keys"] = np.array(list(tm.keys()))
    out["timing"] = np.array(list(tm.values()))
    return out


def _work(args):
    global LOG
    system, traj, variant, mode, levels, stop, LOG = args
    import weakform as wf
    import miosr_select as ms
    from systems import SYSTEMS
    from pipeline_sums import _restrict_cfg
    cfg = _restrict_cfg(SYSTEMS[system])
    grid = get_grid(system, variant)
    outdir = os.path.join(RES, variant if mode == "fit" else "rows", system)
    todo = [li for li in levels
            if not os.path.exists(os.path.join(outdir, f"traj_{traj:04d}_L{li:02d}.npz"))]
    if not todo:
        return traj, 0.0, 0, 0
    feeds = None
    if mode == "rows":       # WDS / WTr rows of the pooled checks: strong PASTIS drift of this trajectory
        z = np.load(os.path.join(HERE, "results", "sums", "pastis", system, f"traj_{traj:04d}.npz"))
        feeds = {li: (z["alpha_pastis_FD1"][li], z["alpha_pastis_Trap"][li]) for li in todo}
    t0 = time.time()
    Ss = wf.simulate_levels(cfg, traj, levels=todo)
    tsim = time.time() - t0
    n_s, n_t = ms.N_SOLVES[0], ms.N_TIMEOUTS[0]
    for li, S in zip(todo, Ss):
        dt = float(cfg.dts[li])
        t1 = time.time()
        try:
            R, res, stats, tm = wf.run_level(
                S, dt, cfg, grid, with_cov=(mode == "fit"), fit=(mode == "fit"), stop=stop,
                log=lambda m: log(f"{system} traj {traj} L{li}: {m}"),
                feed=None if feeds is None else feeds[li])
        except Exception as e:                       # record and go on with the next dt
            log(f"ERROR {system} traj {traj} L{li} ({variant}/{mode}): {type(e).__name__}: {e}")
            continue
        tm["level_total"] = time.time() - t1
        tm["simulate_all_levels"] = tsim
        out = pack_level(R, res, stats, tm, cfg)
        out.update(dt=np.array(dt), level=np.array(li), traj=np.array(traj),
                   K=np.array(grid.K))
        path = os.path.join(outdir, f"traj_{traj:04d}_L{li:02d}.npz")
        np.savez_compressed(path + ".tmp.npz", **out)
        os.replace(path + ".tmp.npz", path)
    return traj, time.time() - t0, ms.N_SOLVES[0] - n_s, ms.N_TIMEOUTS[0] - n_t


def parse_range(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--mode", default="fit", choices=["fit", "rows"])
    ap.add_argument("--variant", default="main")
    ap.add_argument("--n-resamples", type=int, default=100)
    ap.add_argument("--trajs", default=None, help="explicit trajectory ids, e.g. 0-999")
    ap.add_argument("--levels", default=None, help="level indices (default: all dt)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--stop", default=None, choices=["full", "exact", "hw"],
                    help="path stop rule (default: full for double_well, hw otherwise)")
    ap.add_argument("--log", default=LOG)
    a = ap.parse_args()
    LOG = a.log
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    from systems import SYSTEMS
    cfg = SYSTEMS[a.system]
    levels = parse_range(a.levels) if a.levels else list(range(len(cfg.ms)))
    trajs = parse_range(a.trajs) if a.trajs else resample_trajs(a.n_resamples)
    outdir = os.path.join(RES, a.variant if a.mode == "fit" else "rows", a.system)
    os.makedirs(outdir, exist_ok=True)
    get_grid(a.system, a.variant)                  # build once before the workers start
    stop = a.stop or ("full" if a.system == "double_well" else "hw")
    log(f"START weakform system={a.system} mode={a.mode} variant={a.variant} "
        f"trajs={len(trajs)} levels={levels} workers={a.workers} stop={stop}")
    t0 = time.time()
    done = 0
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=20) as pool:
        for traj, secs, ns, nt in pool.imap_unordered(
                _work, [(a.system, t, a.variant, a.mode, levels, stop, LOG) for t in trajs]):
            done += 1
            el = time.time() - t0
            if done <= 3 or done % 5 == 0 or done == len(trajs):
                log(f"{a.system} {a.variant}/{a.mode}: traj {traj} {secs:.0f}s ({ns} MIOSR solves, "
                    f"{nt} timeouts); {done}/{len(trajs)}; elapsed {el/60:.1f} min; "
                    f"ETA {el/done*(len(trajs)-done)/60:.1f} min")
    log(f"END weakform system={a.system} mode={a.mode} variant={a.variant} "
        f"wall={(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
