"""Choosing the number of terms k from the MIOSR best-subset path with an
information criterion (PASTIS, Gerardos & Ronceray, PRL 135, 167401 (2025)),
instead of blocked cross-validation.

For one regression column (drift component or diffusion pair) of one
estimator A v = b with instrument Gram matrix G (see miosr_select.py):

  1. best-subset path, computed once on the full data:
       S_k = MIOSR support with k terms,  v_k = restricted fit on S_k,
       Q_k = (b - A v_k)^T G^{-1} (b - A v_k),   k = 0..kmax   (Q_0: v = 0).
     For least squares Q_k = RSS_k - RSS_full.
  2. noise scale: per-row residual variance of the estimator's target y after
     ordinary least squares on the full instrument dictionary,
       s^2 = (sum y^2 - b^T G^{-1} b) / (N - n_lib).
  3. information of the k-term model  I_k = -Q_k / (2 s^2)
     (I_k - I_j is the Gaussian log-likelihood gain, the paper's I(B)).
  4. PASTIS:  k_hat = argmax_k  I_k - k log(n0 / p).

Robust variant (PASTIS_rob, our addition): with heteroscedastic noise the
chi^2 calibration of I_k fails (a term living in the tails, where the noise
is largest, gains far more than chi^2_1 / 2).  Given H ~ sum_n Var(y_n|x_n)
z_n z_n^T (instrument z), the heteroscedasticity-robust analogue of -2 I_k is
the efficient minimum-distance (GMM) statistic
     W_k = min_{supp v in S_k} (b - A v)^T H^{-1} (b - A v),
which equals Q_k / s^2 exactly when H = s^2 G, and whose differences are
chi^2_1 per superfluous term when H is right.  Same supports S_k (the MIOSR
path), same coefficients; only the information changes.

Every other rule that only needs (Q_k, s^2, N) is evaluated from the same
path (criteria()).  The true coefficients are never used.
"""
import time

import numpy as np
import gurobipy as gp

import miosr_select as ms

KMAX = 12
TIMEOUT = 60.0
P_DEFAULT = 1e-3
EPS_RATIO = 0.1      # dissertation criterion 1 (r_k / r_1 < eps); eps not given there
GAMMA_JUMP = 1.5     # dissertation criterion 2; value used in its Ch. 5


# ---------------------------------------------------------------------------
# targets: sum of y^2 per column, from the saved moments
# ---------------------------------------------------------------------------
def _diag(M):
    return np.diagonal(M, axis1=-2, axis2=-1)


def target_sumsq(s, dt, target, meth, tag):
    """sum_n y_n^2 for every column of the estimator's target y (one block dict
    or summed sums).  See the docstring of estimators.py for the targets."""
    if target == "drift":
        if meth in ("FD1", "Trap"):                          # y = D1/dt
            return _diag(s["S11"]) / dt ** 2
        if meth == "FD2":                                    # y = (4 D1 - D2)/(2 dt)
            S12 = s["S12"]
            return _diag(16 * s["S11"] - 4 * (S12 + S12.T) + s["S22"]) / (4 * dt ** 2)
    else:
        if meth == "FD1":                                    # y = q1/(2 dt)
            return _diag(s["QQ11"]) / (4 * dt ** 2)
        if meth == "FD2":                                    # y = (4 q1 - q2)/(4 dt)
            Q12 = s["QQ12"]
            return _diag(16 * s["QQ11"] - 4 * (Q12 + Q12.T) + s["QQ22"]) / (16 * dt ** 2)
        if meth == "DS":                                     # y = r-pairs/(2 dt)
            return _diag(s[f"RR_{tag}"]) / (4 * dt ** 2)
        if meth == "Trap":                                   # y = s-pairs/dt
            return _diag(s[f"SS_{tag}"]) / dt ** 2
    raise KeyError((target, meth))


def noise_var(b, G, ysq, N):
    """s^2 = (sum y^2 - b^T G^-1 b) / (N - n_lib): residual variance of plain
    least squares on the full instrument dictionary."""
    _, yeff, _ = ms._sqrt_problem(G, b, G)
    return (ysq - float(yeff @ yeff)) / (N - len(b))


# ---------------------------------------------------------------------------
# best-subset path
# ---------------------------------------------------------------------------
def best_subset_path(A, b, G, kmax=KMAX, timeout=TIMEOUT, stop_penalty=None, H=None, resume=None):
    """MIOSR best-subset path k = 0..kmax for one column.

    Each k-solve is warm-started with the (k-1)-term solution.
    stop_penalty = (s2, c): stop as soon as no larger k can maximise
    I_k - c k (uses Q_k >= 0, so I_k <= 0: once -c k < best score, every
    k' >= k loses).  This gives exactly the same argmax as the full path.
    H: scaled variance Gram; then W_k (robust statistic) is computed too, and
    the early stop also waits for the robust criterion (W_k >= 0 likewise).

    Returns dict(coef (K+1, p), Q (K+1,), [W (K+1,)], status (K+1,), secs (K+1,))
    with K = the last k computed.
    """
    X, y, sc = ms._sqrt_problem(A, b, G)
    p = len(b)
    kmax = min(kmax, p)
    c = np.sqrt(np.mean(X ** 2)) or 1.0
    Xc, yc = X / c, y / c
    norms = np.linalg.norm(Xc, axis=0)
    norms[norms == 0] = 1.0
    coefs = [np.zeros(p)]
    Q = [float(y @ y)]
    status = [gp.GRB.OPTIMAL]
    secs = [0.0]
    beta = np.zeros(p)           # coefficients of the X (= sqrt-problem) columns
    W = [] if H is None else [W_stat(A, b, H, [])]
    k0 = 1
    if resume is not None:       # continue a shorter path (resume = its output dict)
        coefs, Q = list(resume["coef"]), list(resume["Q"])
        status, secs = list(resume["status"]), list(resume["secs"])
        if H is not None:
            W = list(resume["W"])
        beta = coefs[-1] / sc
        k0 = len(Q)
    best = (max(-q / (2 * stop_penalty[0]) - stop_penalty[1] * k for k, q in enumerate(Q))
            if stop_penalty else None)
    best_w = (max(-w / 2 - stop_penalty[1] * k for k, w in enumerate(W))
              if (stop_penalty and H is not None) else None)
    for k in range(k0, kmax + 1):
        if stop_penalty is not None and -stop_penalty[1] * k < best and (
                best_w is None or -stop_penalty[1] * k < best_w):
            break
        t0 = time.time()
        opt = ms._MIOSR(target_sparsity=int(k), alpha=0.0, normalize_columns=True,
                        regression_timeout=timeout, initial_guess=(beta * norms)[None, :])
        opt.fit(Xc, yc[:, None])
        ms.N_SOLVES[0] += 1
        if opt.last_status != gp.GRB.OPTIMAL:
            ms.N_TIMEOUTS[0] += 1
        S = np.sort(np.flatnonzero(opt.coef_[0]))
        beta = np.zeros(p)
        if S.size:
            beta[S] = np.linalg.lstsq(X[:, S], y, rcond=None)[0]
        r = y - X @ beta
        coefs.append(beta * sc)
        Q.append(float(r @ r))
        status.append(opt.last_status)
        secs.append(time.time() - t0)
        if H is not None:
            W.append(W_stat(A, b, H, S))
        if stop_penalty is not None:
            best = max(best, -Q[-1] / (2 * stop_penalty[0]) - stop_penalty[1] * k)
            if best_w is not None:
                best_w = max(best_w, -W[-1] / 2 - stop_penalty[1] * k)
    out = dict(coef=np.array(coefs), Q=np.array(Q), status=np.array(status),
               secs=np.array(secs))
    if H is not None:
        out["W"] = np.array(W)
    return out


N_JITTER = [0]


def W_stat(A, b, H, S):
    """min over supp(v) in S of (b - A v)^T H^{-1} (b - A v).
    If H is numerically not positive definite (very uneven weights on an
    ill-conditioned dictionary), a relative diagonal jitter 1e-12 ... 1e-6 is
    added (counted in N_JITTER)."""
    for eps in (0.0, 1e-12, 1e-10, 1e-8, 1e-6):
        Hj = H + eps * np.diag(np.diag(H)) if eps else H
        try:
            w = ms.objective(A, b, Hj, ms.restricted_fit(A, b, Hj, S))
            if eps:
                N_JITTER[0] += 1
            return w
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("variance Gram not positive definite even with jitter 1e-6")


def scaled_H(Hraw, s2, N):
    """Var(y_n | x_n) = kappa u_n with u from the pilot; kappa from the plain
    residual variance: kappa = s^2 N / sum_n u_n (H[0, 0] = sum u: term 0 is 1)."""
    H = np.asarray(Hraw, float)
    return H * (s2 * N / H[0, 0])


# ---------------------------------------------------------------------------
# selection rules evaluated on a saved path
# ---------------------------------------------------------------------------
CRITERIA = ["PASTIS", "PASTIS_p01", "PASTIS_col", "AIC", "BIC",
            "DG_ratio", "DG_jump", "DG_AIC", "DG_BIC", "PASTIS_rob"]
# criteria for which k_hat == kmax triggers a longer path
EXTEND_ON = ("PASTIS", "PASTIS_p01", "PASTIS_col", "BIC", "PASTIS_rob")


def info(Q, s2):
    return -np.asarray(Q) / (2.0 * s2)


def k_ic(Q, s2, penalty):
    """argmax_k I_k - penalty * k (first maximiser)."""
    k = np.arange(len(Q))
    return int(np.argmax(info(Q, s2) - penalty * k))


def criteria(Q, s2, N, n0, n_lib, p=P_DEFAULT, W=None):
    """k_hat of every rule.  Q: path objective, s2: noise scale, N: rows,
    n0: whole vector library of the target, n_lib: library of this column,
    W: robust statistic along the path (PASTIS_rob; -1 if not available)."""
    Q = np.asarray(Q, float)
    out = {
        "PASTIS": k_ic(Q, s2, np.log(n0 / p)),
        "PASTIS_p01": k_ic(Q, s2, np.log(n0 / 0.01)),
        "PASTIS_col": k_ic(Q, s2, np.log(n_lib / p)),
        "AIC": k_ic(Q, s2, 1.0),
        "BIC": k_ic(Q, s2, 0.5 * np.log(N)),
    }
    # Gurevich (2025), PhD dissertation, Sec. 4.1, with r_k = residual norm of
    # the best k-term model: RSS_k = RSS_full + Q_k, RSS_full = s2 (N - n_lib)
    rss = s2 * (N - n_lib) + Q
    r = np.sqrt(np.maximum(rss, 0))
    K = len(Q) - 1
    # 1. smallest k >= 1 with r_k / r_1 < eps (none: K, i.e. censored)
    ok = np.flatnonzero(r[1:] / r[1] < EPS_RATIO) + 1 if K >= 1 else []
    out["DG_ratio"] = int(ok[0]) if len(ok) else K
    # 2. largest k with r_{k-1} / r_k > gamma (none: 0)
    jump = np.flatnonzero(r[:-1] / r[1:] > GAMMA_JUMP) + 1
    out["DG_jump"] = int(jump[-1]) if len(jump) else 0
    # 3. AIC / BIC with the RSS (unknown-variance Gaussian) likelihood
    k = np.arange(len(Q))
    out["DG_AIC"] = int(np.argmin(N * np.log(rss / N) + 2 * k))
    out["DG_BIC"] = int(np.argmin(N * np.log(rss / N) + k * np.log(N)))
    out["PASTIS_rob"] = (-1 if W is None else
                         int(np.argmax(-0.5 * np.asarray(W) - np.log(n0 / p) * k)))
    return out
