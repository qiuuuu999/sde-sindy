"""Shared helpers for the Lorenz weak-form study (results/lorenz_fix/).
Test-function families are objects with .eval(X) -> (n, M) and .K, so they plug into
weakform.LevelData / rows_pass1 / rows_pass2 / rows_cov unchanged (src/ defaults untouched)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'src'), ROOT]
import numpy as np
import weakform as wf
from systems import SYSTEMS, eval_dict
from pipeline_sums import _restrict_cfg
from truth import true_drift, true_diffusion
from make_tables_pastis import col_names

CFG = _restrict_cfg(SYSTEMS['lorenz'])
TD = true_drift('lorenz', CFG.drift_E)
TQ = true_diffusion('lorenz', CFG.diff_E, CFG.pairs)
DN = col_names('lorenz', 'diff')
SHOW = ['Σ11', 'Σ22', 'Σ31', 'Σ33']
CACHE = os.path.join(ROOT, 'results', 'lorenz_fix', 'cache')
TRAJS = list(range(450, 460))
LEVELS = {0.001: 5, 0.006: 10, 0.02: 14}
CONST = int(np.flatnonzero((CFG.diff_E == 0).all(1))[0])     # index of the constant term in Phi


def term_name(e):
    s = [f's{i + 1}' + (f'^{p}' if p > 1 else '') for i, p in enumerate(e) if p]
    return '1' if not s else '·'.join(s)


def load(t, dt):
    return np.load(os.path.join(CACHE, f'traj{t}.npz'))[f'L{LEVELS[dt]}']


# ---------------------------------------------------------------------------
# test-function families
# ---------------------------------------------------------------------------
_GRIDS = {}


def box_grid(n):
    """n^3 Gaussian box grid, same spec as the main 6^3 grid / gridcheck (1-99%, width = spacing).
    n = 6 is the saved main grid (bit-identical)."""
    if n not in _GRIDS:
        if n == 6:
            from run_weakform import get_grid
            _GRIDS[n] = get_grid('lorenz', 'main')
        else:
            wf.GRID_SPECS.setdefault('t%d' % n, {})['lorenz'] = (n, (0.01, 0.99), 1.0)
            _GRIDS[n] = wf.make_grid('lorenz', 't%d' % n)[0]
    return _GRIDS[n]


class Modulated:
    """Rows K_j(x) * T_t(x) for every base bump j and modulator t (W_base x T_i).
    Column order: t-major ([K T_0 | K T_1 | ...])."""

    def __init__(self, base, mods, name=''):
        self.base, self.mods, self.name = base, mods, name
        self.Kb = base.K
        self.T = len(mods(np.zeros((1, 3))).T)
        self.K = self.Kb * self.T
        self.base_of = np.tile(np.arange(self.Kb), self.T)

    def eval(self, X):
        Kx = self.base.eval(X)
        M = self.mods(X)
        return (Kx[:, None, :] * M[:, :, None]).reshape(len(X), -1)


def fourier(freqs):
    def f(X):
        cols = [np.ones(len(X))]
        for k in freqs:
            for i in range(3):
                cols += [np.sin(k * X[:, i]), np.cos(k * X[:, i])]
        return np.stack(cols, 1)
    return f


def dict_mods(X):
    return eval_dict(np.ascontiguousarray(X), CFG.diff_E, CFG.diff_sin)


def ones_mod(X):
    return np.ones((len(X), 1))


class PointBumps:
    """Isotropic Gaussian bumps at arbitrary centres (k-means), width_j = distance to the
    nearest other centre x `ratio`; optional order-1 polynomial modulation u = (x - c_j) / w_j."""

    def __init__(self, centers, widths, order=0):
        self.c = np.asarray(centers, float)
        self.w = np.asarray(widths, float)
        self.order = order
        self.Kb = len(self.c)
        self.K = self.Kb * (1 + 3 * order)
        self.base_of = np.tile(np.arange(self.Kb), 1 + 3 * order)

    def eval(self, X):
        d2 = (X ** 2).sum(1)[:, None] - 2 * X @ self.c.T + (self.c ** 2).sum(1)[None, :]
        K0 = np.exp(-0.5 * np.maximum(d2, 0) / self.w[None, :] ** 2)
        if not self.order:
            return K0
        parts = [K0] + [K0 * (X[:, i:i + 1] - self.c[None, :, i]) / self.w[None, :] for i in range(3)]
        return np.concatenate(parts, 1)


def kmeans_bumps(K, order=0, ratio=1.0, seed=0, npts=200_000):
    from sklearn.cluster import KMeans
    X = np.concatenate([load(t, 0.001) for t in TRAJS])
    X = X[np.random.default_rng(seed).choice(len(X), npts, replace=False)]
    km = KMeans(K, n_init=3, random_state=seed).fit(X)
    c = km.cluster_centers_
    d = np.sqrt(((c[:, None, :] - c[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    return PointBumps(c, ratio * d.min(1), order)


# ---------------------------------------------------------------------------
# rows and true-support least squares
# ---------------------------------------------------------------------------
def rows(S, dt, fam, weights='kernel', chunk=None):
    """WTr rows with the TRUE drift fed (as weakform_lorenz_shapecheck.py).  Returns
    dict(Ad, Bd, Aq, Bq, Bq_left, mass): drift WTr, diffusion WTr, the left-point
    noise-free target Z^T 2 Sigma_true(X_n), and Z^T 1."""
    old = wf.CHUNK
    if chunk:
        wf.CHUNK = chunk
    try:
        L = wf.LevelData(S, dt, CFG, fam, weights=weights)
        R = wf.rows_pass1(L)
        R.update(wf.rows_pass2(L, TD, TD))
    finally:
        wf.CHUNK = old
    Ad, Bd = wf.systems_of(R, dt, 'drift', 'WTr')
    Aq, Bq = wf.systems_of(R, dt, 'diff', 'WTr')
    return dict(Ad=Ad, Bd=Bd, Aq=Aq, Bq=Bq, Bq_left=2 * R['Ap0'] @ TQ,
                Atr=Aq, mass=R['Ap0'][:, CONST], N=R['N'])


def tsls(A, B, T, w=None):
    """True-support LS: (estimates (p, ncol), rel err per column; nan for zero columns).
    w: optional row weights (rows multiplied by w)."""
    if w is not None:
        A, B = A * w[:, None], B * w[:, None]
    X = np.zeros(T.shape)
    err = []
    for c in range(T.shape[1]):
        s = np.flatnonzero(T[:, c])
        if s.size:
            X[s, c] = np.linalg.lstsq(A[:, s], B[:, c], rcond=None)[0]
        n = np.linalg.norm(T[:, c])
        err.append(np.linalg.norm(X[:, c] - T[:, c]) / n if n else np.nan)
    return X, np.array(err)


def cond(A, w=None):
    if w is not None:
        A = A * w[:, None]
    sv = np.linalg.svd(A / np.linalg.norm(A, axis=0), compute_uv=False)
    return sv[0] / sv[-1]
