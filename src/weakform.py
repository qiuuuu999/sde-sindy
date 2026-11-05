"""Weak-form (spatial test function) version of the drift / diffusion
regressions, following Eshwar & Honnavar, arXiv:2603.20904, Sec. 3.4-3.7 and
Algorithm 1.  See results/weakform/WEAKFORM_DESIGN.md for the derivation.

Every strong-form estimator of estimators.py is "instrument x row", summed over
the rows n of one trajectory:  Z^T X v = Z^T y  with instrument Z = Theta0.
The weak form replaces the instrument by Gaussian kernels on a fixed spatial
grid, K_j(X_n), evaluated at the left end point only:

    rows j = 1..K:   sum_n K_j(X_n) y_n  =  sum_n K_j(X_n) x_n^T v

and solves the K x p system by least squares on the K rows (the paper's
B ~ A c).  Targets y_n (left-point Ito sums, never X_{n+1} in the instrument):
  drift  WF1 : D1/dt                        regressors Theta0
  drift  WF2 : (4 D1 - D2)/(2 dt)           Theta0         (Richardson)
  drift  WTr : D1/dt                        (Theta0+Theta1)/2  (IV, as strong Trap)
  diff   WF1 : q1/(2 dt)                    Phi0
  diff   WF2 : (4 q1 - q2)/(4 dt)           Phi0
  diff   WDS : r r/(2 dt), r = D1 - dt b    Phi0           (paper eq. 25 analogue)
  diff   WTr : s s/dt, s = D1 - dt/2 (b0+b1)  Phi0 + Phi1
With the instrument K replaced by Theta0 (weights = dictionary) every system
is exactly the strong-form normal equations (identity check, Phase 1a).

Noise covariance of the rows (weighted PASTIS): leading order, Gaussian
increments with covariance a dt (a = sigma sigma^T = 2 Sigma):
  drift WF1/WTr: C = sum_n K_n K_n^T a_ii / dt
  drift WF2    : C = sum_n Kt_n Kt_n^T a_ii / dt,     Kt_n = 1.5 K_n - 0.5 K_{n-1}
  diff  WF1    : C = sum_n K_n K_n^T u^b / 4
  diff  WF2    : C = [sum K3_n K3_n^T u^b + 2 sum K_n K_n^T u^b] / 16,  K3_n = 3 K_n - K_{n-1}
  diff  WDS    : C = sum_n K_n K_n^T u / 4
  diff  WTr    : C = sum_n K_n K_n^T u
with u = a_ii a_ll + a_il^2 (pair (i, l)) and u^b = u + dt (a_ii b_l^2 + a_ll b_i^2
+ 2 a_il b_i b_l) (the drift mean kept in the squared increments).  a, b come
from a weak-form pilot: plain least squares of WF2 on the full library.
These K x K Grams only set the selection weights; they are computed on an
evenly spaced subsample of at most COV_ROWS rows n (with X_{n-1} of the same n,
so the lag structure is exact) and scaled by N / n_sub.  Rows and coefficients
always use every data point.
"""
import time

import numpy as np
import gurobipy as gp
from numba import njit
from scipy.linalg.blas import dsyrk

import miosr_select as ms
import pastis
from systems import eval_dict, SYSTEMS
from pipeline import _simulate
from pipeline_sums import _restrict_cfg

DRIFT_METHODS = ["WF1", "WF2", "WTr"]
DIFF_METHODS = ["WF1", "WF2", "WDS", "WTr"]
STRONG_OF = {"WF1": "FD1", "WF2": "FD2", "WTr": "Trap", "WDS": "DS"}
CHUNK = 32768
COV_ROWS = 200_000                 # covariance Grams: evenly spaced subsample of rows
FLOOR = 0.1                       # pilot a_ii floored at FLOOR x its data mean


# ---------------------------------------------------------------------------
# test-function grid
# ---------------------------------------------------------------------------
GRID_SPECS = {
    # variant -> system -> (bumps per coordinate, (q_lo, q_hi), width / spacing)
    "main": {"double_well": (40, (0.01, 0.99), 1.0),
             "vdp": (15, (0.01, 0.99), 1.0),
             "lorenz": (6, (0.01, 0.99), 1.0)},
    # double-well sensitivity: grid reaching into the noisy tails (same spacing ~)
    "wide": {"double_well": (60, (0.0005, 0.9995), 1.0)},
    # double-well sensitivity: the paper's overlap h / spacing = 2.2
    "paperh": {"double_well": (40, (0.01, 0.99), 2.2)},
}
# drop bumps whose mean weight over the pilot data < PRUNE x the largest
PRUNE = {"double_well": 1e-3, "vdp": 1e-3, "lorenz": 1e-2}


class Grid:
    def __init__(self, centers, widths, keep):
        self.centers = [np.asarray(c, float) for c in centers]      # per coordinate
        self.widths = np.asarray(widths, float)
        self.keep = np.asarray(keep, dtype=np.int64)                  # (K, d) multi-indices
        self.K = len(self.keep)

    def to_dict(self):
        return {"centers": [c.tolist() for c in self.centers], "widths": self.widths.tolist(),
                "keep": self.keep.tolist()}

    @classmethod
    def from_dict(cls, z):
        return cls(z["centers"], z["widths"], z["keep"])

    def eval(self, X):
        """(n, K) kernel values, max value 1."""
        if not hasattr(self, "_cpad"):
            nmax = max(len(c) for c in self.centers)
            self._cpad = np.zeros((len(self.centers), nmax))
            self._nc = np.array([len(c) for c in self.centers], dtype=np.int64)
            for i, c in enumerate(self.centers):
                self._cpad[i, :len(c)] = c
        out = np.empty((X.shape[0], self.K))
        _kernel_eval(np.ascontiguousarray(X, dtype=np.float64), self._cpad, self._nc,
                     self.widths, self.keep, out)
        return out


class PolyGrid(Grid):
    """Bump x polynomial test functions.  Same bumps (same `keep`,
    never re-pruned) as the base grid; per kept bump j and coordinate i,
    u_i = (x_i - c_{j,i}) / w_i (from the bump's own centre, in units of its width).
      order 0: K_j                      order 1: + K_j u_i
      order 2: + K_j P2(u_i), P2(u) = (3 u^2 - 1) / 2
    Columns: [K | K u_1 .. K u_d | K P2(u_1) .. K P2(u_d)].  Not used by any default run."""

    def __init__(self, grid, order=1):
        super().__init__(grid.centers, grid.widths, grid.keep)
        self.order = int(order)
        self.Kb = len(self.keep)
        d = len(self.centers)
        self.K = self.Kb * (1 + d * min(self.order, 2) if self.order else 1)
        self._ck = np.stack([self.centers[i][self.keep[:, i]] for i in range(d)], axis=1)

    def eval(self, X):
        K0 = Grid.eval(_BaseView(self), X)
        if self.order == 0:
            return K0
        U = (X[:, None, :] - self._ck[None, :, :]) / self.widths[None, None, :]   # (n, Kb, d)
        parts = [K0] + [K0 * U[:, :, i] for i in range(U.shape[2])]
        if self.order >= 2:
            parts += [K0 * (1.5 * U[:, :, i] ** 2 - 0.5) for i in range(U.shape[2])]
        return np.concatenate(parts, axis=1)


class _BaseView:
    """The base bumps of a PolyGrid seen as a plain Grid (for Grid.eval)."""

    def __init__(self, pg):
        self.centers, self.widths, self.keep, self.K = pg.centers, pg.widths, pg.keep, pg.Kb
        if hasattr(pg, "_cpad"):
            self._cpad, self._nc = pg._cpad, pg._nc


@njit(cache=True)
def _kernel_eval(X, cpad, nc, widths, keep, out):
    n, d = X.shape
    g = np.empty((d, cpad.shape[1]))
    for r in range(n):
        for i in range(d):
            for a in range(nc[i]):
                u = (X[r, i] - cpad[i, a]) / widths[i]
                g[i, a] = np.exp(-0.5 * u * u)
        for j in range(keep.shape[0]):
            acc = 1.0
            for i in range(d):
                acc *= g[i, keep[j, i]]
            out[r, j] = acc


def make_grid(system, variant="main", pilot_trajs=(0, 1, 2)):
    """Bumps on a grid between the q_lo and q_hi quantiles of pilot trajectories
    (finest level), width = ratio x spacing; bumps with (almost) no data dropped."""
    cfg = SYSTEMS[system]
    n_per, (qlo, qhi), ratio = GRID_SPECS[variant][system]
    X = np.concatenate([simulate_levels(cfg, t, levels=[0])[0] for t in pilot_trajs])
    lo, hi = np.quantile(X, qlo, axis=0), np.quantile(X, qhi, axis=0)
    centers = [np.linspace(lo[i], hi[i], n_per) for i in range(cfg.d)]
    widths = ratio * (hi - lo) / (n_per - 1)
    full = np.array(np.meshgrid(*[np.arange(n_per)] * cfg.d, indexing="ij")).reshape(cfg.d, -1).T
    g = Grid(centers, widths, full)
    mass = np.zeros(g.K)
    for i0 in range(0, len(X), CHUNK):
        mass += g.eval(X[i0:i0 + CHUNK]).sum(0)
    mass /= len(X)
    keep = full[mass >= PRUNE[system] * mass.max()]
    return Grid(centers, widths, keep), dict(n_pilot=len(X), lo=lo.tolist(), hi=hi.tolist(),
                                              K_full=len(full), K=len(keep))


# ---------------------------------------------------------------------------
# simulation: the same Euler-Maruyama paths (same seeds) as the strong form
# ---------------------------------------------------------------------------
class _Collector:
    def __init__(self, m):
        self.m = int(m)
        self.parts = []
        self.tail = None

    def feed(self, buf, g0, n):
        m = self.m
        first = ((g0 + 1 + m - 1) // m) * m
        j0 = first - (g0 + 1)
        if j0 < n:
            self.parts.append(buf[j0:n:m].copy())


def simulate_levels(cfg, traj_id, levels=None, T=None):
    """Sampled path of trajectory traj_id at every level (or the given level
    indices): list of (Ns, d) arrays, row 0 = the initial condition.  Same
    samples as pipeline_sums.SumLevel sees (same seed and kernel)."""
    import copy
    if T is not None:
        cfg = copy.copy(cfg)
        cfg.T = float(T)
    li = range(len(cfg.ms)) if levels is None else levels
    cols = [_Collector(cfg.ms[i]) for i in li]
    for _ in _simulate(cfg, cfg.seed_base + int(traj_id), cols,
                       lambda lv, b, g0, n, ge: lv.feed(b, g0, n), []):
        pass
    out = []
    for c in cols:
        out.append(np.concatenate([c.tail] + c.parts, axis=0))   # tail = x0 (set by _simulate)
    return out


# ---------------------------------------------------------------------------
# rows of one level
# ---------------------------------------------------------------------------
def _pp(D, pairs):
    return np.stack([D[:, i] * D[:, j] for (i, j) in pairs], axis=1)


class LevelData:
    """Sampled path S (Ns, d) of one level; chunked access to rows n = 0..Ns-3."""

    def __init__(self, S, dt, cfg, grid, weights="kernel"):
        self.S, self.dt, self.cfg, self.grid = S, dt, cfg, grid
        self.N = S.shape[0] - 2
        self.weights = weights
        self.cov_idx = np.unique(np.linspace(0, self.N - 1, min(self.N, COV_ROWS)).round().astype(np.int64))

    def chunks(self):
        S = self.S
        for i0 in range(0, self.N, CHUNK):
            i1 = min(self.N, i0 + CHUNK)
            X0, X1, X2 = S[i0:i1], S[i0 + 1:i1 + 1], S[i0 + 2:i1 + 2]
            Xm = S[max(i0 - 1, 0):i1 - 1] if i0 > 0 else np.concatenate([S[:1], S[:i1 - 1]])
            yield i0, X0, X1, X2, Xm

    def cov_chunks(self):
        """Subsampled rows for the covariance Grams: (X0, X1, Xm) at n in cov_idx."""
        S, idx = self.S, self.cov_idx
        for i0 in range(0, len(idx), CHUNK):
            n = idx[i0:i0 + CHUNK]
            yield S[n], S[n + 1], S[np.maximum(n - 1, 0)]

    def dicts(self, X):
        cfg = self.cfg
        Th = eval_dict(np.ascontiguousarray(X), cfg.drift_E, False)
        Ph = Th if cfg.same_dict else eval_dict(np.ascontiguousarray(X), cfg.diff_E, cfg.diff_sin)
        return Th, Ph

    def instr(self, X, Th, Ph):
        """Instrument for drift rows and for diffusion rows."""
        if self.weights == "kernel":
            K = self.grid.eval(X)
            return K, K
        return Th, Ph                                  # identity check: strong form


def rows_pass1(L, with_cov=True):
    """Rows that need no drift estimate (every data point)."""
    cfg = L.cfg
    out = {}
    for i0, X0, X1, X2, Xm in L.chunks():
        Th0, Ph0 = L.dicts(X0)
        Th1, Ph1 = L.dicts(X1)
        Zd, Zp = L.instr(X0, Th0, Ph0)
        D1, D2 = X1 - X0, X2 - X0
        new = {"A0": Zd.T @ Th0, "A1": Zd.T @ Th1, "B1": Zd.T @ D1, "B2": Zd.T @ D2,
               "Q1": Zp.T @ _pp(D1, cfg.pairs), "Q2": Zp.T @ _pp(D2, cfg.pairs),
               "Phisum": Ph0.sum(0)}
        if cfg.same_dict and Zp is Zd:
            new["Ap0"], new["Ap1"] = new["A0"], new["A1"]
        else:
            new["Ap0"], new["Ap1"] = Zp.T @ Ph0, Zp.T @ Ph1
        for k, v in new.items():
            out[k] = out[k] + v if k in out else v.copy()
    out["N"] = L.N
    return out


def rows_cov(L, pilot):
    """All row-covariance Grams on the row subsample, scaled by N / n_sub:
      Ch_K, Ch_Kt, Ch_K3          shapes for PASTIS_h (noise constant per data point)
      Cd_K_i, Cd_Kt_i             drift, weights a_ii (pilot)
      Cq_u_c, Cq_ub_c, Cq_K3ub_c  diffusion pair c, weights u, u^b (pilot)"""
    cfg, dt = L.cfg, L.dt
    out = {}
    for X0, X1, Xm in L.cov_chunks():
        Th0, Ph0 = L.dicts(X0)
        K0, Km = L.grid.eval(X0), L.grid.eval(Xm)
        Kt, K3 = 1.5 * K0 - 0.5 * Km, 3.0 * K0 - Km
        a, aii = _aii(Ph0, pilot, cfg)
        b = Th0 @ pilot["alpha"]
        new = {"Ch_K": _gram(K0, None), "Ch_Kt": _gram(Kt, None), "Ch_K3": _gram(K3, None)}
        for i in range(cfg.d):
            new[f"Cd_K_{i}"] = _gram(K0, aii[i])
            new[f"Cd_Kt_{i}"] = _gram(Kt, aii[i])
        for c, (i, j) in enumerate(cfg.pairs):
            if i == j:
                aij = aii[i]
            else:
                lim = np.sqrt(aii[i] * aii[j])
                aij = np.clip(a[:, c], -lim, lim)
            u = aii[i] * aii[j] + aij ** 2
            ub = u + dt * (aii[i] * b[:, j] ** 2 + aii[j] * b[:, i] ** 2 + 2 * aij * b[:, i] * b[:, j])
            new[f"Cq_u_{c}"] = _gram(K0, u)
            new[f"Cq_ub_{c}"] = _gram(K0, ub)
            new[f"Cq_K3ub_{c}"] = _gram(K3, ub)
        for k, v in new.items():
            out[k] = out[k] + v if k in out else v
    f = L.N / len(L.cov_idx)
    out = {k: v * f for k, v in out.items()}
    out["cov_rows"] = len(L.cov_idx)
    return out


def _aii(Ph0, pilot, cfg):
    a = 2.0 * (Ph0 @ pilot["beta"])                   # (n, P) a = 2 Sigma
    return a, [np.maximum(a[:, cfg.pairs.index((i, i))], pilot["floor"][i]) for i in range(cfg.d)]


def rows_pass2(L, a_fd1, a_tr):
    """Drift-corrected diffusion rows (WDS, WTr) (every data point)."""
    cfg, dt = L.cfg, L.dt
    out = {}
    for i0, X0, X1, X2, Xm in L.chunks():
        Th0, Ph0 = L.dicts(X0)
        Th1, _ = L.dicts(X1)
        Zd, Zp = L.instr(X0, Th0, Ph0)
        D1 = X1 - X0
        r = D1 - dt * (Th0 @ a_fd1)
        s = D1 - 0.5 * dt * ((Th0 + Th1) @ a_tr)
        new = {"Rds": Zp.T @ _pp(r, cfg.pairs), "Rtr": Zp.T @ _pp(s, cfg.pairs)}
        for k, v in new.items():
            out[k] = out[k] + v if k in out else v
    return out


def _gram(Z, w):
    """Z^T diag(w) Z (w >= 0) via a symmetric rank-k update."""
    A = Z if w is None else Z * np.sqrt(np.maximum(w, 0.0))[:, None]
    G = dsyrk(1.0, A, trans=1)
    return np.triu(G) + np.triu(G, 1).T


def systems_of(R, dt, target, meth):
    """(A (K, p), B (K, ncol)) of one estimator from the rows."""
    if target == "drift":
        if meth == "WF1":
            return R["A0"], R["B1"] / dt
        if meth == "WF2":
            return R["A0"], (4 * R["B1"] - R["B2"]) / (2 * dt)
        if meth == "WTr":
            return 0.5 * (R["A0"] + R["A1"]), R["B1"] / dt
    else:
        if meth == "WF1":
            return R["Ap0"], R["Q1"] / (2 * dt)
        if meth == "WF2":
            return R["Ap0"], (4 * R["Q1"] - R["Q2"]) / (4 * dt)
        if meth == "WDS":
            return R["Ap0"], R["Rds"] / (2 * dt)
        if meth == "WTr":
            return R["Ap0"] + R["Ap1"], R["Rtr"] / dt
    raise KeyError((target, meth))


def hcov_of(R, target, meth):
    """Row-covariance shape if the noise variance were the same at every data
    point (the weak-form analogue of strong plain PASTIS); scale from the residual."""
    if target == "drift":
        return R["Ch_Kt"] if meth == "WF2" else R["Ch_K"]
    return (R["Ch_K3"] + 2 * R["Ch_K"]) / 16 if meth == "WF2" else R["Ch_K"]


def cov_of(R, dt, target, meth, c):
    """Noise covariance (K, K) of the rows of column c (see module docstring)."""
    if target == "drift":
        if meth in ("WF1", "WTr"):
            return R[f"Cd_K_{c}"] / dt
        if meth == "WF2":
            return R[f"Cd_Kt_{c}"] / dt
    else:
        if meth == "WF1":
            return R[f"Cq_ub_{c}"] / 4
        if meth == "WF2":
            return (R[f"Cq_K3ub_{c}"] + 2 * R[f"Cq_ub_{c}"]) / 16
        if meth == "WDS":
            return R[f"Cq_u_{c}"] / 4
        if meth == "WTr":
            return R[f"Cq_u_{c}"]
    raise KeyError((target, meth))


# ---------------------------------------------------------------------------
# least squares on the rows
# ---------------------------------------------------------------------------
def sqrt_rows(A, b):
    """Column-equilibrated QR of the K x p row system: ||b - A v||^2 =
    ||y - X (v / sc)||^2 + rss_full with X = R (p x p), y = Q^T b."""
    sc = np.linalg.norm(A, axis=0)
    sc[sc == 0] = 1.0
    sc = 1.0 / sc
    Q, Rm = np.linalg.qr(A * sc[None, :])
    y = Q.T @ b
    rss_full = float(b @ b - y @ y)
    return Rm, y, sc, max(rss_full, 0.0)


def lstsq_full(A, b):
    X, y, sc, _ = sqrt_rows(A, b)
    return np.linalg.lstsq(X, y, rcond=None)[0] * sc


class Whitener:
    """C = L L^T; W(S) = min_{supp v in S} ||L^-1 (b - A v)||^2.  Cholesky with
    a relative diagonal jitter 1e-12 ... 1e-6 if needed (recorded)."""

    def __init__(self, C, A, b):
        for eps in (0.0, 1e-12, 1e-10, 1e-8, 1e-6):
            Cj = C + eps * np.diag(np.diag(C)) if eps else C
            try:
                Lc = np.linalg.cholesky(Cj)
                break
            except np.linalg.LinAlgError:
                continue
        else:
            raise np.linalg.LinAlgError("row covariance not positive definite")
        self.jitter = eps
        self.Aw = np.linalg.solve(Lc, A)
        self.bw = np.linalg.solve(Lc, b)
        self.scale = 1.0
        self.raw_full = self._raw(np.arange(A.shape[1]))     # full-library minimum

    def _raw(self, S):
        S = np.asarray(S, dtype=int)
        if S.size == 0:
            return float(self.bw @ self.bw)
        coef = np.linalg.lstsq(self.Aw[:, S], self.bw, rcond=None)[0]
        r = self.bw - self.Aw[:, S] @ coef
        return float(r @ r)

    def W(self, S):
        """(raw(S) - raw(full library)) / scale >= 0: the chi^2-type statistic of
        leaving out the other terms (same argmax as raw(S); allows the exact early stop)."""
        return max(self._raw(S) - self.raw_full, 0.0) / self.scale


def best_subset_path(X, y, sc, kmax, timeout, stats=None, resume=None, record=None):
    """MIOSR best-subset path on the p x p square-root problem (X, y) of the
    rows (same solver settings and warm starts as pastis.best_subset_path).
    stats: {name: (whitener or None, s2 or None, penalty)}: along the path the
    information of each rule is I_k = -Q_k/(2 s2) (whitener None) or -W_k/2;
    the path stops (exactly) once no larger k can win argmax I_k - penalty k
    for any rule (I_k <= 0 for all of them).  stats None: no early stop.
    record: rules whose W is recorded along the path (default: stats)."""
    p = X.shape[1]
    kmax = min(kmax, p)
    c = np.sqrt(np.mean(X ** 2)) or 1.0
    Xc, yc = X / c, y / c
    norms = np.linalg.norm(Xc, axis=0)
    norms[norms == 0] = 1.0
    stats = stats or {}
    rec = record if record is not None else stats
    whs = {n: w for n, (w, _, _) in rec.items() if w is not None}
    if resume is None:
        coefs, Q, status, secs = [np.zeros(p)], [float(y @ y)], [gp.GRB.OPTIMAL], [0.0]
        Wp = {n: [w.W([])] for n, w in whs.items()}
        beta = np.zeros(p)
        k0 = 1
    else:
        coefs, Q, status, secs = (list(resume[k]) for k in ("coef", "Q", "status", "secs"))
        Wp = {n: list(resume["W"][n]) for n in whs}
        beta = coefs[-1] / sc
        k0 = len(Q)

    def info(n, k):
        w, s2, _ = stats[n]
        return -Q[k] / (2 * s2) if w is None else -Wp[n][k] / 2

    best = {n: max(info(n, k) - stats[n][2] * k for k in range(len(Q))) for n in stats}
    for k in range(k0, kmax + 1):
        if stats and all(-stats[n][2] * k < best[n] for n in stats):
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
        for n, w in whs.items():
            Wp[n].append(w.W(S))
        for n in stats:
            best[n] = max(best[n], info(n, k) - stats[n][2] * k)
    return dict(coef=np.array(coefs), Q=np.array(Q), status=np.array(status),
                secs=np.array(secs), W={n: np.array(v) for n, v in Wp.items()})


def penalties(n0, Ndata, p=pastis.P_DEFAULT):
    pen = np.log(n0 / p)
    return {"PASTIS": pen, "PASTIS_h": pen, "PASTIS_w": pen, "BIC": 0.5 * np.log(Ndata)}


def choose(P, s2, pens):
    """k_hat of every rule on a computed path (-1: rule not available)."""
    Q = P["Q"]
    k = np.arange(len(Q))
    out = {}
    for n, pen in pens.items():
        if n in ("PASTIS", "BIC"):
            I = -Q / (2 * s2)
        elif n in P["W"]:
            I = -P["W"][n] / 2
        else:
            out[n] = -1
            continue
        out[n] = int(np.argmax(I - pen * k))
    return out


RULES = ["PASTIS", "PASTIS_h", "PASTIS_w", "BIC"]
EXTEND_ON = ("PASTIS_h", "PASTIS_w")   # plain PASTIS and BIC are censored at kmax instead


def fit_column(A, b, C, Ch, n0, Ndata, kmax=pastis.KMAX, timeout=pastis.TIMEOUT,
               stop="exact", rules=RULES, log=None, cap=None):
    """Path + rules for one column of one weak-form estimator.
      PASTIS   : rows treated as equally noisy, s2 = RSS_full / (K - p)
      PASTIS_h : row covariance s2_h x Ch (noise constant per data point), s2_h from
                 the full-library GLS residual (the analogue of strong plain PASTIS)
      PASTIS_w : row covariance C from the pilot noise model (no free scale)
      BIC      : plain information, penalty (1/2) log N_data
    stop: "full"  (k = 0..kmax; every rule exact up to kmax),
          "exact" (exact early stop for all four rules),
          "hw"    (exact early stop for PASTIS_h and PASTIS_w only; plain PASTIS and BIC
                   are then censored at the last computed k, recorded as k_last).
    k_hat = kmax under PASTIS_h or PASTIS_w -> path extended by 6 (plain PASTIS
    and BIC, which badly over-select on weak rows, are reported censored at kmax)."""
    K, pl = A.shape
    X, y, sc, rss = sqrt_rows(A, b)
    rank = np.linalg.matrix_rank(X)
    s2 = rss / max(K - rank, 1)
    pens = {n: v for n, v in penalties(n0, Ndata).items() if n in rules}
    whs, jit = {}, {}
    for n, Cn in (("PASTIS_h", Ch), ("PASTIS_w", C)):
        if n not in pens or Cn is None:
            continue
        try:
            w = Whitener(Cn, A, b)
        except np.linalg.LinAlgError:
            if log:
                log(f"row covariance not positive definite: {n} unavailable here")
            continue
        if n == "PASTIS_h":
            w.scale = w.raw_full / max(K - rank, 1)            # s2_h
        whs[n], jit[n] = w, w.jitter
    stats = {n: (whs.get(n), s2, pen) for n, pen in pens.items()
             if n in ("PASTIS", "BIC") or n in whs}
    stop_stats = stats if stop != "hw" else {n: v for n, v in stats.items() if n in whs}
    if stop == "hw" and not stop_stats:
        stop_stats = stats
    cap = KMAX_CAP_DEFAULT if cap is None else cap
    km = min(kmax, pl, cap)
    P = None
    while True:
        if stop == "full":
            P = best_subset_path_full(X, y, sc, km, timeout, stats, P)
        else:
            P = best_subset_path(X, y, sc, km, timeout, stats=stop_stats, resume=P,
                                 record=stats)
        Kc = len(P["Q"]) - 1
        crit = choose(P, s2, pens)
        hit = [r for r, v in crit.items() if v == Kc and r in EXTEND_ON]
        if not hit or Kc < km or km >= min(pl, cap):
            break
        km = min(km + 6, pl, cap)
        if log:
            log(f"k_hat = kmax for {hit}; extending the path to kmax = {km}")
    P.update(s2=s2, crit=crit, rss_full=rss, rank=rank, jitter=jit, kmax_used=km,
             k_last=len(P["Q"]) - 1,
             hit_cap=float(any(crit[r] == len(P["Q"]) - 1 and len(P["Q"]) - 1 >= cap
                               for r in EXTEND_ON if r in crit)),
             s2_h=(whs["PASTIS_h"].scale if "PASTIS_h" in whs else np.nan),
             Wraw_full_w=(whs["PASTIS_w"].raw_full if "PASTIS_w" in whs else np.nan))
    return P


def best_subset_path_full(X, y, sc, kmax, timeout, stats, resume):
    """Full path k = 0..kmax that still records W for every whitener."""
    return best_subset_path(X, y, sc, kmax, timeout, stats=None, resume=resume, record=stats)


def pilot_fit(R, dt, cfg):
    """Truth-free noise model for weighted PASTIS: WF2 drift and diffusion by
    plain least squares on the rows, full library (no selection); a_ii floored
    at FLOOR x its data mean."""
    A, B = systems_of(R, dt, "drift", "WF2")
    alpha = np.stack([lstsq_full(A, B[:, c]) for c in range(B.shape[1])], axis=1)
    A, B = systems_of(R, dt, "diff", "WF2")
    beta = np.stack([lstsq_full(A, B[:, c]) for c in range(B.shape[1])], axis=1)
    mean_a = 2 * (R["Phisum"] @ beta) / R["N"]
    floor = np.array([max(FLOOR * mean_a[cfg.pairs.index((i, i))], 1e-12) for i in range(cfg.d)])
    return {"alpha": alpha, "beta": beta, "floor": floor}


def pilot_fit_trap(L, R, dt, cfg):
    """Trapezoid pilot: WTr drift by LS on the rows, then WTr diffusion rows with that
    drift (an extra pass over the data) and LS on them; a_ii floored as in pilot_fit."""
    A, B = systems_of(R, dt, "drift", "WTr")
    alpha = np.stack([lstsq_full(A, B[:, c]) for c in range(B.shape[1])], axis=1)
    Rt = dict(R)
    Rt.update(rows_pass2(L, alpha, alpha))
    A, B = systems_of(Rt, dt, "diff", "WTr")
    beta = np.stack([lstsq_full(A, B[:, c]) for c in range(B.shape[1])], axis=1)
    mean_a = 2 * (R["Phisum"] @ beta) / R["N"]
    floor = np.array([max(FLOOR * mean_a[cfg.pairs.index((i, i))], 1e-12) for i in range(cfg.d)])
    return {"alpha": alpha, "beta": beta, "floor": floor}


def n0_of(cfg, target):
    if target == "drift":
        return cfg.drift_E.shape[0] * cfg.d
    return cfg.diff_E.shape[0] * len(cfg.pairs)


def fit_target(R, dt, cfg, target, meths, kmax=pastis.KMAX, timeout=pastis.TIMEOUT,
               stop="exact", rules=RULES, log=None):
    res, stats = {}, []
    n0 = n0_of(cfg, target)
    for meth in meths:
        A, B = systems_of(R, dt, target, meth)
        Ch = hcov_of(R, target, meth) if "Ch_K" in R else None
        has_c = ("Cd_K_0" if target == "drift" else "Cq_u_0") in R
        n_s, n_t, t0 = ms.N_SOLVES[0], ms.N_TIMEOUTS[0], time.time()
        for c in range(B.shape[1]):
            C = cov_of(R, dt, target, meth, c) if has_c else None
            res[(target, meth, c)] = fit_column(A, B[:, c], C, Ch, n0, R["N"], kmax, timeout,
                                                stop, rules, log, cap=KMAX_CAP.get(cfg.name))
        stats.append((target, meth, ms.N_SOLVES[0] - n_s, ms.N_TIMEOUTS[0] - n_t,
                      time.time() - t0))
    return res, stats


# Pilot for the weighted-PASTIS covariance.  "wf2": WF2 drift + diffusion by LS on the rows
# (DW, VdP).  "trap": WTr drift + WTr diffusion by LS (Lorenz; added Oct 25 after the WF2
# pilot overestimated the Lorenz row noise by 1e2-1e5 at dt >= 0.006, see
# results/weakform/calibration_weighted.md).
PILOT = {"lorenz": "trap"}
# Oct 25: the path is never extended beyond the cap ("hit cap" = not exact).  Lorenz: 12,
# i.e. no extension (WF1 diffusion always hits it: its O(dt) bias lies outside the sin
# dictionary, and solves at k > 12 with p = 35 take up to the 60 s timeout each).
KMAX_CAP = {"lorenz": 12}
KMAX_CAP_DEFAULT = 24

FEED_RULE = "PASTIS_w"     # drift rule whose WF1 / WTr drift feeds WDS / WTr diffusion


def feed_drift(res, meth, cfg, p):
    coef = np.zeros((p, cfg.d))
    for c in range(cfg.d):
        P = res[("drift", meth, c)]
        k = next(P["crit"][r] for r in (FEED_RULE, "PASTIS_h", "PASTIS") if P["crit"][r] >= 0)
        coef[:, c] = P["coef"][k]
    return coef


# ---------------------------------------------------------------------------
# one level of one trajectory
# ---------------------------------------------------------------------------
def run_level(S, dt, cfg, grid, weights="kernel", with_cov=True, fit=True,
              kmax=pastis.KMAX, timeout=pastis.TIMEOUT, stop="exact", log=None, feed=None):
    """Rows of one level and (fit=True) every estimator's path and rules.
    Order: pass 1 rows -> pilot -> covariance Grams (row subsample) -> drift fits
    (all rules) -> the FEED_RULE WF1 / WTr drift feeds pass 2 (WDS / WTr rows)
    -> diffusion fits.  fit=False (pooled checks): rows only; the
    WDS / WTr drift is `feed` = (alpha_FD1, alpha_Trap) if given (the pooled checks
    pass the strong-form PASTIS drift of the same trajectory), else full-library LS."""
    L = LevelData(S, dt, cfg, grid, weights)
    tm = {}
    t = time.time()
    R = rows_pass1(L, with_cov)
    tm["rows1"] = time.time() - t
    pilot = None
    if with_cov:
        pilot = (pilot_fit_trap(L, R, dt, cfg) if PILOT.get(cfg.name) == "trap"
                 else pilot_fit(R, dt, cfg))
        t = time.time()
        R.update(rows_cov(L, pilot))
        tm["cov"] = time.time() - t
    res, stats = {}, []
    t = time.time()
    if fit:
        r_d, s_d = fit_target(R, dt, cfg, "drift", DRIFT_METHODS, kmax, timeout, stop, log=log)
        res.update(r_d)
        stats += s_d
        a1 = feed_drift(r_d, "WF1", cfg, R["A0"].shape[1])
        at = feed_drift(r_d, "WTr", cfg, R["A0"].shape[1])
    elif feed is not None:
        a1, at = feed
    else:
        def ls(m):
            A, B = systems_of(R, dt, "drift", m)
            return np.stack([lstsq_full(A, B[:, c]) for c in range(B.shape[1])], axis=1)
        a1, at = ls("WF1"), ls("WTr")
    tm["fit_drift"] = time.time() - t
    t = time.time()
    R.update(rows_pass2(L, a1, at))
    tm["rows2"] = time.time() - t
    t = time.time()
    if fit:
        r_q, s_q = fit_target(R, dt, cfg, "diff", DIFF_METHODS, kmax, timeout, stop, log=log)
        res.update(r_q)
        stats += s_q
    tm["fit_diff"] = time.time() - t
    R["alpha_feed_WF1"], R["alpha_feed_WTr"] = a1, at
    if pilot is not None:
        R["pilot_alpha"], R["pilot_beta"], R["pilot_floor"] = (pilot["alpha"], pilot["beta"],
                                                                pilot["floor"])
    return R, res, stats, tm
