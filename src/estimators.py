"""Drift/diffusion SINDy estimators of Wanner & Mezic, written in terms of the
sums that enter the normal equations, so they can be streamed.

Notation (paper eq. 6.1): rows n = 0..N-1, Theta_l = theta(X_{t_{n+l}}),
D_l^i = X^i_{t_{n+l}} - X^i_{t_n}.

Pass-1 sums (no drift estimate needed)
  G   = Theta0^T Theta0          M   = Theta0^T Theta1
  B1  = Theta0^T D1              B2  = Theta0^T D2
  Gp  = Phi0^T Phi0              Mp  = Phi0^T Phi1        (diffusion dictionary Phi)
  Q1  = Phi0^T (D1^i * D1^j)     Q2  = Phi0^T (D2^i * D2^j)   for pairs i >= j
Pass-2 sums (need the drift estimates of the same trajectory and dt)
  Rds = Phi0^T (r^i r^j),  r = D1 - dt Theta0 alpha_FD1                    (6.13/6.14)
  Rtr = Phi0^T (s^i s^j),  s = D1 - dt/2 (Theta0 + Theta1) alpha_Trap      (6.17/6.18)

Linear systems
  drift FD1  (4.7) : G alpha = B1/dt
  drift FD2  (6.4) : G alpha = (4 B1 - B2)/(2 dt)
  drift Trap (6.9) : 1/2 (G + M) alpha = B1/dt
  diff  FD1  (4.8) : Gp beta = Q1/(2 dt)
  diff  FD2  (6.16): Gp beta = (4 Q1 - Q2)/(4 dt)
  diff  DS   (6.14): Gp beta = Rds/(2 dt)       [PDF typo: written as 1/dt (D - Theta alpha)^2, without Theta0^T]
  diff  Trap (6.18): (Gp + Mp) beta = Rtr/dt    [PDF omits the Theta0^T on the right-hand side]
All are solved with sequentially thresholded least squares (Brunton et al. 2016),
applying the same thresholding loop to the (square) system A v = b.
"""
import numpy as np

DRIFT_METHODS = ["FD1", "FD2", "Trap"]
DIFF_METHODS = ["FD1", "FD2", "DS", "Trap"]


def pair_products(D, pairs):
    return np.stack([D[:, i] * D[:, j] for (i, j) in pairs], axis=1)


def _wT(A, w):
    return A.T if w is None else (A * w[:, None]).T


def pass1_sums(Th0, Th1, Ph0, Ph1, D1, D2, pairs, w=None, same_dict=False):
    """Sums over a block of rows.  w: optional row weights (used by the
    population/quadrature tests; None means plain sums)."""
    T0w = _wT(Th0, w)
    out = {"G": T0w @ Th0, "M": T0w @ Th1, "B1": T0w @ D1, "B2": T0w @ D2}
    if same_dict:
        P0w = T0w
        out["Gp"] = out["G"]
        out["Mp"] = out["M"]
    else:
        P0w = _wT(Ph0, w)
        out["Gp"] = P0w @ Ph0
        out["Mp"] = P0w @ Ph1
    out["Q1"] = P0w @ pair_products(D1, pairs)
    out["Q2"] = P0w @ pair_products(D2, pairs)
    return out


def pass2_sums(Th0p, Th1p, Ph0, D1, a_fd1, a_tr, dt, pairs, w=None):
    """Th0p/Th1p: primary drift dictionary evaluated at rows n and n+1;
    a_fd1, a_tr: (k_primary, d) drift coefficient estimates."""
    r = D1 - dt * (Th0p @ a_fd1)
    s = D1 - 0.5 * dt * ((Th0p + Th1p) @ a_tr)
    P0w = _wT(Ph0, w)
    return {"Rds": P0w @ pair_products(r, pairs), "Rtr": P0w @ pair_products(s, pairs)}


def add_into(acc, new):
    for key, v in new.items():
        if key in acc:
            acc[key] += v
        else:
            acc[key] = v.copy()


# ----------------------------------------------------------------------------
# Sparse solver
# ----------------------------------------------------------------------------
def _solve(A, b):
    try:
        x = np.linalg.solve(A, b)
        if np.all(np.isfinite(x)):
            return x
    except np.linalg.LinAlgError:
        pass
    return np.linalg.lstsq(A, b, rcond=None)[0]


def stlsq(A, b, lam, scale, maxit=10):
    """Sequentially thresholded least squares on the square system A v = b.
    `scale` is a symmetric diagonal equilibration (1/sqrt(diag of the Gram
    matrix)); it changes only floating-point conditioning, not the solution."""
    k = len(b)
    As = A * scale[:, None] * scale[None, :]
    bs = b * scale

    def sub(mask):
        v = np.zeros(k)
        idx = np.flatnonzero(mask)
        if idx.size:
            v[idx] = _solve(As[np.ix_(idx, idx)], bs[idx]) * scale[idx]
        return v

    mask = np.ones(k, bool)
    v = sub(mask)
    for _ in range(maxit):
        new = np.abs(v) >= lam
        if np.array_equal(new, mask):
            break
        mask = new
        v = sub(mask)
    return v


def _scale_from(G):
    dg = np.abs(np.diag(G)).copy()
    dg[dg == 0] = 1.0
    return 1.0 / np.sqrt(dg)


def solve_columns(A, Bmat, lam, scale):
    return np.stack([stlsq(A, Bmat[:, c], lam, scale) for c in range(Bmat.shape[1])], axis=1)


def estimate_drift(acc, dt, lam, cols=None):
    """Returns {method: alpha (k, d)} using dictionary columns `cols` (subset of
    the accumulated drift dictionary)."""
    G, M, B1, B2 = acc["G"], acc["M"], acc["B1"], acc["B2"]
    if cols is not None:
        ix = np.ix_(cols, cols)
        G, M, B1, B2 = G[ix], M[ix], B1[cols], B2[cols]
    sc = _scale_from(G)
    return {
        "FD1": solve_columns(G, B1 / dt, lam, sc),
        "FD2": solve_columns(G, (4 * B1 - B2) / (2 * dt), lam, sc),
        "Trap": solve_columns(0.5 * (G + M), B1 / dt, lam, sc),
    }


def estimate_diffusion(acc1, acc2, dt, lam):
    Gp, Mp = acc1["Gp"], acc1["Mp"]
    sc = _scale_from(Gp)
    return {
        "FD1": solve_columns(Gp, acc1["Q1"] / (2 * dt), lam, sc),
        "FD2": solve_columns(Gp, (4 * acc1["Q1"] - acc1["Q2"]) / (4 * dt), lam, sc),
        "DS": solve_columns(Gp, acc2["Rds"] / (2 * dt), lam, sc),
        "Trap": solve_columns(Gp + Mp, acc2["Rtr"] / dt, lam, sc),
    }
