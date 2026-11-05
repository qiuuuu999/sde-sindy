"""PASTIS fits of every drift / diffusion estimator from saved sums.

Per column (drift component / diffusion pair), per estimator and dt: the
MIOSR best-subset path is computed once on the full data (pastis.py), k is
chosen by PASTIS, and every other rule is evaluated on the same path.
Same linear systems as fit_miosr.py; no cross-validation.
"""
import time

import numpy as np

import miosr_select as ms
import pastis
from fit_miosr import drift_system, diff_system, DRIFT_METHODS, DIFF_METHODS


def full_sums(z, li):
    """Unpacked sums (L, K, ...) -> dict of whole-trajectory sums at level li."""
    keys = [k for k in z if np.ndim(z[k]) >= 2 and k != "dts" and not k.startswith("alpha_")]
    return {k: z[k][li].sum(0) for k in keys}


def fit_column(A, b, G, ysq, N, n0, kmax=pastis.KMAX, timeout=pastis.TIMEOUT,
               stop="full", p=pastis.P_DEFAULT, log=None, Hraw=None):
    """One column.  stop:
      "full"   path k = 0..kmax (all criteria exact up to kmax);
      "pastis" stop once PASTIS(p, n0) is decided (exact PASTIS, nothing else);
      "ic"     stop once PASTIS(p, n0), PASTIS(0.01), PASTIS(n_lib) and robust
               PASTIS are all decided (AIC, BIC and the thesis rules then see a
               shorter path: their k_hat is a lower bound when it equals the last k).
    If a rule in pastis.EXTEND_ON picks the last computed k = kmax, the path
    is recomputed with kmax + 6 (until it is not, or kmax = n_lib).
    Hraw: unscaled variance Gram (pipeline_sums.variance_grams) -> PASTIS_rob."""
    n_lib = len(b)
    s2 = pastis.noise_var(b, G, ysq, N)
    H = None if Hraw is None else pastis.scaled_H(Hraw, s2, N)
    if H is not None:
        try:
            pastis.W_stat(A, b, H, [])
        except np.linalg.LinAlgError:
            if log:
                log("variance Gram not positive definite: PASTIS_rob falls back to plain PASTIS here")
            H = s2 * G                                  # W_k = Q_k / s^2
    if stop == "full":
        pen = None
    elif stop == "pastis":
        pen = np.log(n0 / p)
    elif stop == "ic":
        pen = min(np.log(n0 / p), np.log(n0 / 0.01), np.log(n_lib / p))
    else:
        raise KeyError(stop)
    km = min(kmax, n_lib)
    P = None
    while True:
        P = pastis.best_subset_path(A, b, G, km, timeout,
                                    stop_penalty=None if pen is None else (s2, pen), H=H,
                                    resume=P)
        secs = P["secs"].sum()
        K = len(P["Q"]) - 1
        crit = pastis.criteria(P["Q"], s2, N, n0, n_lib, p, W=P.get("W"))
        hit = [c for c in (pastis.EXTEND_ON if stop == "full" else
                           ("PASTIS",) if stop == "pastis" else
                           [c for c in pastis.EXTEND_ON if c != "BIC"])
               if crit[c] == K]
        if not hit or K < km or km >= n_lib:
            break
        if log:
            log(f"k_hat = kmax = {km} for {hit}; extending the path to kmax = {km + 6}")
        km = min(km + 6, n_lib)
    P.update(s2=s2, crit=crit, secs_total=secs, kmax_used=km, extended=km > min(kmax, n_lib))
    return P


def _n0(z, target):
    p = z["G"].shape[-1] if target == "drift" else z["Gp"].shape[-1]
    ncol = z["B1"].shape[-1] if target == "drift" else z["Q1"].shape[-1]
    return p * ncol


def fit_all(z, tag="pastis", kmax=pastis.KMAX, timeout=pastis.TIMEOUT, stop="full", log=None):
    """All estimators, all levels, for one dataset (unpacked sums).

    Returns (res, stats):
      res[f'{target}__{meth}']            (L, p, ncol)  PASTIS (p = 0.001) coefficients
      res[f'k_{target}__{meth}__{crit}']  (L, ncol)     k_hat of each rule
      res[f'path_{...}']                  path arrays, padded with nan / 0:
          coef (L, ncol, Kp+1, p), Q (L, ncol, Kp+1), status, secs (L, ncol, Kp+1),
          s2, ysq, N (L, ncol)
      stats: rows (target, method, level, solves, timeouts, secs)
    """
    L = len(z["dts"])
    cols = {}
    stats = []
    for li in range(L):
        full = full_sums(z, li)
        dt = float(z["dts"][li])
        N = float(full["nrows"])
        for target, meths in (("drift", DRIFT_METHODS), ("diff", DIFF_METHODS)):
            n0 = _n0(z, target)
            for meth in meths:
                A, B, G = (drift_system(full, dt, meth) if target == "drift"
                           else diff_system(full, dt, meth, tag))
                ysq = pastis.target_sumsq(full, dt, target, meth, tag)
                n_s, n_t, t0 = ms.N_SOLVES[0], ms.N_TIMEOUTS[0], time.time()
                Hkey = ("Hd" if target == "drift" else
                        "Hqb" if (meth in ("FD1", "FD2") and "Hqb" in full) else "Hq")
                for c in range(B.shape[1]):
                    Hraw = full[Hkey][c].astype(float) if Hkey in full else None
                    P = fit_column(A, B[:, c], G, ysq[c], N, n0, kmax, timeout, stop, log=log,
                                   Hraw=Hraw)
                    P.update(ysq=ysq[c], N=N)
                    cols[(target, meth, li, c)] = P
                stats.append((target, meth, li, ms.N_SOLVES[0] - n_s,
                              ms.N_TIMEOUTS[0] - n_t, time.time() - t0))
    return assemble(cols, L), stats


def assemble(cols, L):
    res = {}
    keys = sorted({(t, m) for (t, m, _, _) in cols})
    for (t, m) in keys:
        ncol = 1 + max(c for (tt, mm, _, c) in cols if (tt, mm) == (t, m))
        Ps = [[cols[(t, m, li, c)] for c in range(ncol)] for li in range(L)]
        p = Ps[0][0]["coef"].shape[1]
        Kp = max(len(P["Q"]) for row in Ps for P in row)
        coef = np.zeros((L, ncol, Kp, p))
        Q = np.full((L, ncol, Kp), np.nan)
        W = np.full((L, ncol, Kp), np.nan)
        st = np.zeros((L, ncol, Kp), dtype=np.int16)
        sec = np.zeros((L, ncol, Kp))
        for li in range(L):
            for c in range(ncol):
                P = Ps[li][c]
                n = len(P["Q"])
                coef[li, c, :n] = P["coef"]
                Q[li, c, :n] = P["Q"]
                if "W" in P:
                    W[li, c, :n] = P["W"]
                st[li, c, :n] = P["status"]
                sec[li, c, :n] = P["secs"]
        base = f"{t}__{m}"
        res[f"path_coef__{base}"] = coef
        res[f"path_Q__{base}"] = Q
        res[f"path_W__{base}"] = W
        res[f"path_status__{base}"] = st
        res[f"path_secs__{base}"] = sec
        for f in ("s2", "ysq", "N"):
            res[f"path_{f}__{base}"] = np.array([[Ps[li][c][f] for c in range(ncol)]
                                                 for li in range(L)])
        res[f"path_kmax__{base}"] = np.array([[Ps[li][c]["kmax_used"] for c in range(ncol)]
                                              for li in range(L)])
        for crit in pastis.CRITERIA:
            res[f"k_{base}__{crit}"] = np.array([[Ps[li][c]["crit"][crit] for c in range(ncol)]
                                                 for li in range(L)])
        kh = res[f"k_{base}__PASTIS"]
        res[base] = np.stack([np.stack([coef[li, c, kh[li, c]] for c in range(ncol)], axis=1)
                              for li in range(L)])
    return res


def fit_drift_for_pass2(blocks, dt, meth, n0, kmax=pastis.KMAX, timeout=pastis.TIMEOUT):
    """Drift (FD1 or Trap) chosen by PASTIS(p = 0.001) for one level; used inside
    run_sums to build the Drift-Sub / trapezoidal diffusion sums.  Early-stopped
    path: same k_hat as the full path."""
    full = {}
    for s in blocks:
        for k, v in s.items():
            full[k] = full[k] + v if k in full else v.copy()
    A, B, G = drift_system(full, dt, meth)
    ysq = pastis.target_sumsq(full, dt, "drift", meth, None)
    N = float(full["nrows"])
    coef = np.zeros(B.shape)
    n_s, n_t, t0 = ms.N_SOLVES[0], ms.N_TIMEOUTS[0], time.time()
    ks = []
    for c in range(B.shape[1]):
        P = fit_column(A, B[:, c], G, ysq[c], N, n0, kmax, timeout, stop="pastis")
        k = P["crit"]["PASTIS"]
        coef[:, c] = P["coef"][k]
        ks.append(k)
    return coef, dict(k=ks, solves=ms.N_SOLVES[0] - n_s, timeouts=ms.N_TIMEOUTS[0] - n_t,
                      secs=time.time() - t0)
