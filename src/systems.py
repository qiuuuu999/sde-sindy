"""SDE definitions (Euler-Maruyama kernels) and dictionaries, as specified in
Wanner & Mezic (arXiv:2306.17814v2), Section 7.

Nothing in this file knows the true SINDy coefficients; those live in truth.py
and are used only for scoring.
"""
import itertools
import numpy as np
from numba import njit


# ----------------------------------------------------------------------------
# RNG helpers (numba has its own per-process Mersenne Twister state)
# ----------------------------------------------------------------------------
@njit(cache=True)
def nb_seed(seed):
    np.random.seed(seed)


@njit(cache=True)
def nb_normals(d):
    out = np.empty(d)
    for j in range(d):
        out[j] = np.random.normal(0.0, 1.0)
    return out


# ----------------------------------------------------------------------------
# Euler-Maruyama chunk kernels.  x is updated in place; out[k] = state after
# step k+1 of this chunk.
# ----------------------------------------------------------------------------
@njit(cache=True)
def em_double_well(x, n, h, out):
    # (7.1): dX = (-X^3 + X/2) dt + (1 + X^2/4) dW
    sq = np.sqrt(h)
    y = x[0]
    for k in range(n):
        dw = sq * np.random.normal(0.0, 1.0)
        y = y + (-y * y * y + 0.5 * y) * h + (1.0 + 0.25 * y * y) * dw
        out[k, 0] = y
    x[0] = y


@njit(cache=True)
def em_vdp(x, n, h, out):
    # (7.2): drift (x2, (1-x1^2) x2 - x1); sigma = 1/2 diag(1+0.3 x2, 0.5+0.2 x1)
    sq = np.sqrt(h)
    a = x[0]
    b = x[1]
    for k in range(n):
        dw1 = sq * np.random.normal(0.0, 1.0)
        dw2 = sq * np.random.normal(0.0, 1.0)
        na = a + b * h + 0.5 * (1.0 + 0.3 * b) * dw1
        nb = b + ((1.0 - a * a) * b - a) * h + 0.5 * (0.5 + 0.2 * a) * dw2
        a = na
        b = nb
        out[k, 0] = a
        out[k, 1] = b
    x[0] = a
    x[1] = b


@njit(cache=True)
def em_lorenz(x, n, h, out):
    # (7.3): Lorenz drift (10, 28, 8/3);
    # sigma = [[1+sin x2, 0, sin x1], [0, 1+sin x3, 0], [sin x1, 0, 1-sin x2]]
    sq = np.sqrt(h)
    a = x[0]
    b = x[1]
    c = x[2]
    for k in range(n):
        w1 = sq * np.random.normal(0.0, 1.0)
        w2 = sq * np.random.normal(0.0, 1.0)
        w3 = sq * np.random.normal(0.0, 1.0)
        s1 = np.sin(a)
        s2 = np.sin(b)
        s3 = np.sin(c)
        na = a + 10.0 * (b - a) * h + (1.0 + s2) * w1 + s1 * w3
        nb = b + (a * (28.0 - c) - b) * h + (1.0 + s3) * w2
        nc = c + (a * b - (8.0 / 3.0) * c) * h + s1 * w1 + (1.0 - s2) * w3
        a = na
        b = nb
        c = nc
        out[k, 0] = a
        out[k, 1] = b
        out[k, 2] = c
    x[0] = a
    x[1] = b
    x[2] = c


@njit(cache=True)
def em_ou(x, n, h, out):
    # Test system: dX = -1.0 X dt + 0.5 dW (theta, s fixed; see tests)
    sq = np.sqrt(h)
    y = x[0]
    for k in range(n):
        y = y - 1.0 * y * h + 0.5 * sq * np.random.normal(0.0, 1.0)
        out[k, 0] = y
    x[0] = y


# ----------------------------------------------------------------------------
# Dictionaries: monomials (optionally of sin(x)), given an exponent table.
# ----------------------------------------------------------------------------
def monomial_exponents(d, maxdeg):
    """All exponent tuples with total degree <= maxdeg, graded order."""
    out = []
    for deg in range(maxdeg + 1):
        for e in itertools.product(range(deg + 1), repeat=d):
            if sum(e) == deg:
                out.append(e)
    # within a degree: x1-heavy first (x1^deg, x1^(deg-1) x2, ...)
    out.sort(key=lambda e: (sum(e), [-v for v in e]))
    return np.array(out, dtype=np.int64)


def term_names(E, var="x", sin=False):
    names = []
    for e in E:
        parts = []
        for j, p in enumerate(e):
            if p == 0:
                continue
            base = f"sin({var}{j+1})" if sin else f"{var}{j+1}"
            parts.append(base if p == 1 else f"{base}^{p}")
        names.append("*".join(parts) if parts else "1")
    return names


@njit(cache=True)
def eval_dict(X, E, use_sin):
    n, d = X.shape
    k = E.shape[0]
    maxdeg = 0
    for c in range(k):
        for j in range(d):
            if E[c, j] > maxdeg:
                maxdeg = E[c, j]
    out = np.empty((n, k))
    pw = np.empty((d, maxdeg + 1))
    for r in range(n):
        for j in range(d):
            v = X[r, j]
            if use_sin:
                v = np.sin(v)
            pw[j, 0] = 1.0
            for p in range(1, maxdeg + 1):
                pw[j, p] = pw[j, p - 1] * v
        for c in range(k):
            acc = 1.0
            for j in range(d):
                acc *= pw[j, E[c, j]]
            out[r, c] = acc
    return out


def nice_grid(lo, hi, h):
    """Sampling periods 1-1.5-2-3-4-6-8 x 10^k in [lo, hi], as integer multiples m of h."""
    mant = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    vals = []
    for p in range(-6, 2):
        for mt in mant:
            v = mt * 10.0 ** p
            if lo * (1 - 1e-9) <= v <= hi * (1 + 1e-9):
                vals.append(v)
    ms = sorted(set(int(round(v / h)) for v in vals))
    return np.array(ms, dtype=np.int64)


class SystemConfig:
    def __init__(self, name, d, kernel, h, T, ms, drift_E, drift_variants, primary,
                 diff_E, diff_sin, lam_drift, lam_diff, seed_base,
                 fixed_drift_m, fixed_diff_m, T_checkpoints):
        self.name = name
        self.d = d
        self.kernel = kernel
        self.h = h
        self.T = T
        self.ms = np.asarray(ms, dtype=np.int64)
        self.drift_E = drift_E              # superset exponent table for drift
        self.drift_variants = drift_variants  # name -> column indices into drift_E
        self.primary = primary              # variant whose alpha feeds the diffusion estimators
        self.diff_E = diff_E
        self.diff_sin = diff_sin
        # diffusion dictionary identical to (superset) drift dictionary?
        self.same_dict = (not diff_sin) and diff_E.shape == drift_E.shape and np.all(diff_E == drift_E)
        self.lam_drift = lam_drift
        self.lam_diff = lam_diff
        # "main" = threshold stated in the paper; "lam_div10" = 10x smaller
        # (added because the paper's VdP threshold 0.02 exceeds two true
        # diffusion coefficients, 0.01125 and 0.005).
        self.diff_lams = {"main": lam_diff, "lam_div10": lam_diff / 10}
        self.seed_base = seed_base
        self.fixed_drift_m = fixed_drift_m
        self.fixed_diff_m = fixed_diff_m
        self.T_checkpoints = list(T_checkpoints)
        self.pairs = [(i, j) for i in range(d) for j in range(d) if i >= j]

    @property
    def dts(self):
        return self.ms * self.h


def make_systems():
    S = {}
    # ---- 7.1 double well ----
    h = 2e-4
    E = monomial_exponents(1, 14)
    S["double_well"] = SystemConfig(
        "double_well", 1, em_double_well, h, 20000.0,
        nice_grid(0.002, 0.3, h), E, {"main": np.arange(len(E))}, "main",
        E, False, 0.005, 0.001, 1_000_000,
        fixed_drift_m=int(round(0.004 / h)), fixed_diff_m=int(round(0.04 / h)),
        T_checkpoints=[100, 200, 500, 1000, 2000, 5000, 10000, 20000])
    # ---- 7.2 noisy Van der Pol ----
    h = 2e-5
    E = monomial_exponents(2, 6)
    S["vdp"] = SystemConfig(
        "vdp", 2, em_vdp, h, 1000.0,
        nice_grid(2e-4, 0.1, h), E, {"main": np.arange(len(E))}, "main",
        E, False, 0.05, 0.02, 2_000_000,
        fixed_drift_m=int(round(0.008 / h)), fixed_diff_m=int(round(0.008 / h)),
        T_checkpoints=[10, 20, 50, 100, 200, 500, 1000])
    # ---- 7.3 noisy Lorenz ----
    # PDF text says drift monomials "up to degree 4" but the displayed list ends
    # with degree-5 terms.  Accumulate the degree-5 superset and report both.
    E5 = monomial_exponents(3, 5)
    deg = E5.sum(1)
    S["lorenz"] = SystemConfig(
        "lorenz", 3, em_lorenz, h, 1000.0,
        nice_grid(2e-4, 0.1, h), E5,
        {"deg4": np.flatnonzero(deg <= 4), "deg5": np.arange(len(E5))}, "deg4",
        monomial_exponents(3, 4), True, 0.05, 0.02, 3_000_000,
        fixed_drift_m=int(round(0.08 / h)), fixed_diff_m=int(round(0.02 / h)),
        T_checkpoints=[1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
    # ---- OU (tests only) ----
    h = 1e-3
    E = monomial_exponents(1, 2)
    S["ou"] = SystemConfig(
        "ou", 1, em_ou, h, 2000.0, np.array([20, 50, 100, 200, 400]), E,
        {"main": np.arange(len(E))}, "main", E, False, 0.0, 0.0, 9_000_000,
        fixed_drift_m=100, fixed_diff_m=100, T_checkpoints=[500, 1000, 2000])
    # ---- OU with a larger dictionary (MIOSR selection test) ----
    h = 1e-3
    E = monomial_exponents(1, 6)
    S["ou_sel"] = SystemConfig(
        "ou_sel", 1, em_ou, h, 1000.0, nice_grid(0.01, 0.4, h), E,
        {"main": np.arange(len(E))}, "main", E, False, 0.05, 0.01, 9_500_000,
        fixed_drift_m=100, fixed_diff_m=100, T_checkpoints=[])
    return S


SYSTEMS = make_systems()
