"""Aggregation of per-trajectory estimates into the paper's error measures
(Sec. 7):
  Err_m   = ( sum_i ||E(est_i) - true_i||^2 / sum_i ||true_i||^2 )^(1/2)
  Err_var =   sum_i Var(est_i)            / sum_i ||true_i||^2,
            Var(v) = E||v - E v||^2
with E/Var over trajectories, i over drift components (or diffusion pairs i>=j).
We also report the Monte-Carlo noise floor of Err_m, sqrt(Err_var / n_traj):
the value Err_m would take from sampling noise alone with zero bias.
"""
import glob
import os

import numpy as np
import pandas as pd

from systems import SYSTEMS
from truth import true_drift, true_diffusion

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def load(system, tag="full"):
    files = sorted(glob.glob(os.path.join(RESULTS, "estimates", tag, system, "traj_*.npz")))
    if not files:
        raise FileNotFoundError(f"no estimates for {system}/{tag}")
    data = {}
    for f in files:
        z = np.load(f)
        for k in z.files:
            data.setdefault(k, []).append(z[k])
    out = {k: np.stack(v) for k, v in data.items()}
    out["dts"] = out["dts"][0]
    if "T_ck" in out:
        out["T_ck"] = out["T_ck"][0]
    out["n_traj"] = len(files)
    return out


def truth_for(system, key):
    cfg = SYSTEMS[system]
    parts = key.split("__")
    if parts[0] in ("drift", "driftT"):
        return true_drift(system, cfg.drift_E[cfg.drift_variants[parts[1]]])
    return true_diffusion(system, cfg.diff_E, cfg.pairs)


def err_measures(est, truth):
    """est: (n_traj, k, P) -> (Err_m, Err_var, floor, Err_m_debiased)."""
    n = est.shape[0]
    mean = est.mean(0)
    den = np.sum(truth**2)
    bias2 = np.sum((mean - truth) ** 2) / den
    var = np.sum(est.var(0, ddof=1)) / den if n > 1 else np.nan
    floor = np.sqrt(var / n)
    deb = np.sqrt(max(bias2 - var / n, 0.0))
    return np.sqrt(bias2), var, floor, deb


def error_table(system, tag="full"):
    D = load(system, tag)
    rows = []
    for key in D:
        if not (key.startswith("drift__") or key.startswith("diff__")):
            continue
        parts = key.split("__")
        target = "drift" if parts[0] == "drift" else "diffusion"
        variant = parts[1]
        method = parts[-1]
        truth = truth_for(system, key)
        for li, dt in enumerate(D["dts"]):
            em, ev, fl, deb = err_measures(D[key][:, li], truth)
            nnz = np.mean(np.count_nonzero(D[key][:, li], axis=(1, 2)))
            rows.append(dict(system=system, target=target, variant=variant, method=method,
                             dt=dt, n_traj=D["n_traj"], Err_m=em, Err_var=ev,
                             noise_floor=fl, Err_m_debiased=deb, mean_nnz=nnz))
    return pd.DataFrame(rows)


def T_table(system, tag="full"):
    D = load(system, tag)
    cfg = SYSTEMS[system]
    rows = []
    for key in D:
        if not (key.startswith("driftT__") or key.startswith("diffT__")):
            continue
        parts = key.split("__")
        target = "drift" if parts[0] == "driftT" else "diffusion"
        variant = parts[1]
        dt = (cfg.fixed_drift_m if target == "drift" else cfg.fixed_diff_m) * cfg.h
        truth = truth_for(system, key)
        for c, T in enumerate(D["T_ck"]):
            em, ev, fl, deb = err_measures(D[key][:, c], truth)
            rows.append(dict(system=system, target=target, variant=variant, method=parts[-1],
                             dt=dt, T=T, n_traj=D["n_traj"], Err_m=em, Err_var=ev, noise_floor=fl))
    return pd.DataFrame(rows)


def fit_slope(dt, err, floor=None, max_err=np.inf, snr=3.0, min_pts=3):
    """Least-squares slope of log Err_m vs log dt over points that are
    (a) above `snr` x the Monte-Carlo noise floor and (b) below `max_err`
    (to exclude saturation at large dt).  Returns (slope, n_points, dt_lo, dt_hi)."""
    dt = np.asarray(dt, float)
    err = np.asarray(err, float)
    ok = np.isfinite(err) & (err > 0) & (err < max_err)
    if floor is not None:
        ok &= err > snr * np.asarray(floor)
    if ok.sum() < min_pts:
        return np.nan, int(ok.sum()), np.nan, np.nan
    p = np.polyfit(np.log(dt[ok]), np.log(err[ok]), 1)
    return p[0], int(ok.sum()), dt[ok].min(), dt[ok].max()


# fixed "asymptotic" windows (one decade, below saturation) used for the headline slopes
# Chosen by inspection: the decade where FD1 is clearly linear and the second-order
# methods are above the Monte-Carlo/finite-T plateau where possible.
WINDOWS = {("double_well", "drift"): (0.01, 0.1), ("double_well", "diffusion"): (0.006, 0.06),
           ("vdp", "drift"): (0.01, 0.1), ("vdp", "diffusion"): (1e-3, 1e-2),
           ("lorenz", "drift"): (0.004, 0.04), ("lorenz", "diffusion"): (1e-3, 1e-2)}


def window_slope(dt, err, floor, lo, hi, snr=3.0):
    dt, err, floor = map(lambda a: np.asarray(a, float), (dt, err, floor))
    ok = (dt >= lo * (1 - 1e-9)) & (dt <= hi * (1 + 1e-9)) & (err > snr * floor)
    if ok.sum() < 3:
        return np.nan, int(ok.sum())
    return np.polyfit(np.log(dt[ok]), np.log(err[ok]), 1)[0], int(ok.sum())


def slope_table(df):
    rows = []
    for (sysn, tgt, var, meth), g in df.groupby(["system", "target", "variant", "method"]):
        g = g.sort_values("dt")
        s1, n1, lo, hi = fit_slope(g.dt, g.Err_m, g.noise_floor)
        s_all = np.polyfit(np.log(g.dt), np.log(g.Err_m), 1)[0]
        lo, hi = WINDOWS.get((sysn, tgt), (g.dt.min(), g.dt.max()))
        sw, nw = window_slope(g.dt, g.Err_m, g.noise_floor, lo, hi)
        rows.append(dict(system=sysn, target=tgt, variant=var, method=meth,
                         slope_window=sw, n_window=nw, window=f"[{lo:g}, {hi:g}]",
                         slope_signal=s1, n_pts=n1, dt_lo=lo, dt_hi=hi, slope_all_dt=s_all,
                         Err_m_min_dt=g.Err_m.iloc[0], Err_m_max_dt=g.Err_m.iloc[-1],
                         noise_floor_min_dt=g.noise_floor.iloc[0]))
    return pd.DataFrame(rows)
