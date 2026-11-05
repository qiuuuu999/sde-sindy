"""Best-subset term selection with PySINDy's MIOSR, working from the small
per-trajectory sums (Gram matrices) instead of raw data.

Every estimator in estimators.py is a square linear system  A v = b  built from
sums over rows n:
    A = Z^T X,   b = Z^T y,   G = Z^T Z,
with instruments Z = Theta0 (or Phi0), regressors X (Theta0, or
1/2 (Theta0 + Theta1) for the trapezoidal rule) and target y.  For a support S
we use the generalized-IV (2SLS) objective

    Q(v) = (b - A v)^T G^{-1} (b - A v),        supp(v) in S.

When A = G (FD1, FD2, Drift-Sub) this is exactly least squares,
Q(v) = ||y - Theta0 v||^2 - const.  With G = L L^T, Q(v) = ||L^{-1} b - L^{-1} A v||^2,
so MIOSR can be given the p x p "square-root" problem X_eff = L^{-1} A,
y_eff = L^{-1} b (MIOSR only ever uses X^T X and X^T y).

The sparsity level k is never set from the truth.  It is chosen by blocked
K-fold cross-validation over contiguous time blocks of the same trajectory
(see choose_k).
"""
import numpy as np
import gurobipy as gp
import pysindy as ps


class _MIOSR(ps.MIOSR):
    """PySINDy's MIOSR with Gurobi's optimality gap set to zero.

    MIOSR drops the constant y^T y from the objective, so Gurobi's default
    relative gap (1e-4 of |objective| ~ y^T y) can be larger than the
    objective change caused by a weak true term.  We need the exact best
    subset, so the relative gap is 0 and the absolute gap is tiny."""

    def _make_model(self, X, y, k, warm_start=None):
        model, coeff_var = super()._make_model(X, y, k, warm_start)
        model.params.MIPGap = 0.0
        model.params.MIPGapAbs = 1e-12
        model.params.Threads = 1
        return model, coeff_var

    def _regress(self, X, y, k, warm_start=None):
        m, coeff_var = self._make_model(X, y, k, warm_start)
        m.optimize()
        self.last_status = m.Status
        return coeff_var.X


def _sqrt_problem(A, b, G):
    """Equilibrate, then X_eff = L^{-1} A s, y_eff = L^{-1} b (s: column scale)."""
    d = np.abs(np.diag(G)).copy()
    d[d == 0] = 1.0
    s = 1.0 / np.sqrt(d)
    Gs = G * s[:, None] * s[None, :]
    As = A * s[:, None] * s[None, :]
    bs = b * s
    L = np.linalg.cholesky(Gs)
    X = np.linalg.solve(L, As)
    y = np.linalg.solve(L, bs)
    return X, y, s


def restricted_fit(A, b, G, S):
    """Exact minimizer of Q over supp(v) = S (the 2SLS / least-squares refit)."""
    X, y, s = _sqrt_problem(A, b, G)
    v = np.zeros(len(b))
    S = np.asarray(S, dtype=int)
    if S.size:
        coef = np.linalg.lstsq(X[:, S], y, rcond=None)[0]
        v[S] = coef * s[S]
    return v


def objective(A, b, G, v):
    r = b - A @ v
    return float(r @ np.linalg.solve(G, r))


N_SOLVES = [0]
N_TIMEOUTS = [0]


def miosr_support(A, b, G, k, timeout=10):
    """Support of the best k-term model found by PySINDy's MIOSR."""
    X, y, _ = _sqrt_problem(A, b, G)
    # put the problem on an O(1) scale for Gurobi (does not change the argmin)
    c = np.sqrt(np.mean(X ** 2)) or 1.0
    opt = _MIOSR(target_sparsity=int(k), alpha=0.0, normalize_columns=True,
                 regression_timeout=timeout)
    opt.fit(X / c, (y / c)[:, None])
    N_SOLVES[0] += 1
    if opt.last_status != gp.GRB.OPTIMAL:
        N_TIMEOUTS[0] += 1
    return np.sort(np.flatnonzero(opt.coef_[0]))


def path(A, b, G, kmax):
    """Best-subset path k = 1..kmax (used for diagnostics): list of (support, refit coefficients)."""
    out = []
    for k in range(1, kmax + 1):
        S = miosr_support(A, b, G, k)
        out.append((S, restricted_fit(A, b, G, S)))
    return out


def choose_k(blocks, kmax, patience=2):
    """Blocked K-fold CV with the paired one-standard-error rule.

    blocks: list of (A_f, b_f, G_f) for K contiguous time blocks of one dataset.
    For fold f, fit the best k-term model on the other blocks and score it on
    block f by Q_f(v) (= held-out squared prediction error up to a
    k-independent constant for the least-squares estimators).  k is swept
    upward from 0 (the empty model, v = 0: needed because some diffusion
    pairs, e.g. off-diagonal ones, may have no terms at all) and the sweep stops once `patience` consecutive k fail to
    improve the mean CV loss (or at kmax).  k_hat = smallest k whose mean CV
    loss is within one standard error of the best k, where the SE is that of
    the per-fold *differences* L_f(k) - L_f(k_best) (paired, so the large
    fold-to-fold variation of the k-independent constant cancels).

    Returns k_hat, cv (K, k_swept) per-fold losses (column j is k = j).
    """
    K = len(blocks)
    A = sum(x[0] for x in blocks)
    b = sum(x[1] for x in blocks)
    G = sum(x[2] for x in blocks)
    kmax = min(kmax, len(b))
    cols = []
    best, jbest = np.inf, 0
    for k in range(0, kmax + 1):
        col = np.empty(K)
        for f, (Af, bf, Gf) in enumerate(blocks):
            At, bt, Gt = A - Af, b - bf, G - Gf
            S = miosr_support(At, bt, Gt, k) if k else []
            col[f] = objective(Af, bf, Gf, restricted_fit(At, bt, Gt, S))
        cols.append(col)
        if col.mean() < best:
            best, jbest = col.mean(), k
        elif k - jbest >= patience:
            break
    cv = np.stack(cols, axis=1)
    return k_from_cv(cv), cv


def k_from_cv(cv):
    K = cv.shape[0]
    mean = cv.mean(0)
    jb = int(np.argmin(mean))
    diff = cv - cv[:, [jb]]
    se = diff.std(0, ddof=1) / np.sqrt(K)
    ok = np.flatnonzero(diff.mean(0) <= se)
    return int(ok[0])


def select(blocks, kmax):
    """Full selection for one regression column: choose k by CV, then MIOSR
    with that k on all blocks.  Returns (coef, k_hat, cv)."""
    k, cv = choose_k(blocks, kmax)
    A = sum(x[0] for x in blocks)
    b = sum(x[1] for x in blocks)
    G = sum(x[2] for x in blocks)
    S = miosr_support(A, b, G, k) if k else []
    return restricted_fit(A, b, G, S), k, cv
