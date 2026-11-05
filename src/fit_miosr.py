"""MIOSR fits of every drift / diffusion estimator from saved block sums.

Each estimator (estimators.py docstring) is a square system A v = b with
instrument Gram matrix G.  Columns (drift components, diffusion pairs) are
fitted separately; k is chosen per column by blocked CV (miosr_select).
"""
import time

import numpy as np

import miosr_select as ms

DRIFT_METHODS = ["FD1", "FD2", "Trap"]
DIFF_METHODS = ["FD1", "FD2", "DS", "Trap"]


def drift_system(s, dt, meth):
    """s: sums of one block (dict). Returns (A, B (p, d), G)."""
    G, M, B1, B2 = s["G"], s["M"], s["B1"], s["B2"]
    if meth == "FD1":
        return G, B1 / dt, G
    if meth == "FD2":
        return G, (4 * B1 - B2) / (2 * dt), G
    if meth == "Trap":
        return 0.5 * (G + M), B1 / dt, G
    raise KeyError(meth)


def diff_system(s, dt, meth, tag="miosr"):
    Gp, Mp, Q1, Q2 = s["Gp"], s["Mp"], s["Q1"], s["Q2"]
    if meth == "FD1":
        return Gp, Q1 / (2 * dt), Gp
    if meth == "FD2":
        return Gp, (4 * Q1 - Q2) / (4 * dt), Gp
    if meth == "DS":
        return Gp, s[f"Rds_{tag}"] / (2 * dt), Gp
    if meth == "Trap":
        return Gp + Mp, s[f"Rtr_{tag}"] / dt, Gp
    raise KeyError(meth)


def _fit_columns(systems, kmax):
    """systems: list over blocks of (A, B, G).  Returns coef (p, d), info."""
    ncol = systems[0][1].shape[1]
    p = systems[0][1].shape[0]
    coef = np.zeros((p, ncol))
    ks, cvs = [], []
    n0, to0, t0 = ms.N_SOLVES[0], ms.N_TIMEOUTS[0], time.time()
    for c in range(ncol):
        blocks = [(A, B[:, c], G) for (A, B, G) in systems]
        coef[:, c], k, cv = ms.select(blocks, kmax)
        ks.append(k)
        cvs.append(cv)
    info = dict(k=ks, cv=cvs, solves=ms.N_SOLVES[0] - n0,
                timeouts=ms.N_TIMEOUTS[0] - to0, secs=time.time() - t0)
    return coef, info


def fit_drift(blocks, dt, meth, kmax=10):
    return _fit_columns([drift_system(s, dt, meth) for s in blocks], kmax)


def fit_diff(blocks, dt, meth, kmax=10, tag="miosr"):
    return _fit_columns([diff_system(s, dt, meth, tag) for s in blocks], kmax)


def level_blocks(z, li):
    """Unpacked arrays (L, K, ...) -> list over K of per-block dicts at level li."""
    K = int(z["K"])
    keys = [k for k in z if np.ndim(z[k]) >= 2 and k not in ("dts",)
            and not k.startswith("alpha_")]
    return [{k: z[k][li, f] for k in keys} for f in range(K)]


def fit_all(z, kmax=10, tag="miosr"):
    """All estimators, all levels, for one dataset (unpacked sums).
    Returns {f'drift__{meth}': (L, p, d), f'diff__{meth}': (L, p, P),
             plus k-hats and timing}."""
    L = len(z["dts"])
    out, k_out, stats = {}, {}, []
    for li in range(L):
        blocks = level_blocks(z, li)
        dt = float(z["dts"][li])
        for meth in DRIFT_METHODS:
            c, info = fit_drift(blocks, dt, meth, kmax)
            out.setdefault(f"drift__{meth}", []).append(c)
            k_out.setdefault(f"k_drift__{meth}", []).append(info["k"])
            stats.append(("drift", meth, li, info["solves"], info["timeouts"], info["secs"]))
        for meth in DIFF_METHODS:
            c, info = fit_diff(blocks, dt, meth, kmax, tag)
            out.setdefault(f"diff__{meth}", []).append(c)
            k_out.setdefault(f"k_diff__{meth}", []).append(info["k"])
            stats.append(("diff", meth, li, info["solves"], info["timeouts"], info["secs"]))
    res = {k: np.stack(v) for k, v in out.items()}
    res.update({k: np.array(v) for k, v in k_out.items()})
    return res, stats
