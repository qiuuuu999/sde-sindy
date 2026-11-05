"""Checks of the PASTIS model-selection code (src/pastis.py, src/fit_pastis.py).

1. The target moments sum y^2 used for the noise scale s^2, computed from the
   saved sums, equal a direct computation from the raw sampled path, for every
   estimator (one short double-well trajectory, two sampling levels).
2. s^2 equals the residual variance of an explicit least-squares fit of the
   raw targets on the full dictionary; for the drift s^2 ~ 2 Dbar / dt.
3. The MIOSR path equals exhaustive best-subset search for small k.
4. On a synthetic Gaussian regression with a known sparse model PASTIS picks
   the true k (AIC typically does not).
"""
import copy
import itertools

import numpy as np
import pytest

import pastis
import fit_pastis
import miosr_select as ms
from estimators import pair_products
from pipeline import Level, _simulate
from pipeline_sums import run_trajectory_sums, unpack, _restrict_cfg
from systems import SYSTEMS, eval_dict


def _raw_samples(cfg, traj, m):
    """Sampled path of trajectory `traj` at period m*h (same seed / kernel)."""
    lv = Level(m, cfg.h, cfg)
    got = []

    def feed(lv, buf, g0, n, gend):
        s = lv._samples(buf, g0, n)
        if s is not None:
            got.append(s.copy())

    for _ in _simulate(cfg, cfg.seed_base + traj, [lv], feed, []):
        pass
    # _simulate sets lv.tail = x0 before streaming: recover x0 from a fresh run
    from systems import nb_seed, nb_normals
    nb_seed(cfg.seed_base + traj)
    x0 = nb_normals(cfg.d)
    return np.concatenate([x0[None, :]] + got, axis=0)


@pytest.fixture(scope="module")
def dw_short():
    cfg = copy.copy(SYSTEMS["double_well"])
    cfg.T = 40.0
    out, _ = run_trajectory_sums(cfg, 3, K=2, drift_select="pastis")
    z = unpack({k: np.asarray(v) for k, v in out.items()})
    return cfg, z


@pytest.mark.parametrize("li", [0, 6])
def test_target_moments_match_raw(dw_short, li):
    cfg, z = dw_short
    rc = _restrict_cfg(cfg)
    m = int(rc.ms[li])
    dt = m * rc.h
    S = _raw_samples(rc, 3, m)
    Th = eval_dict(S, rc.drift_E, False)
    D1 = S[1:-1] - S[:-2]
    D2 = S[2:] - S[:-2]
    T0, T1 = Th[:-2], Th[1:-1]
    a1 = z["alpha_pastis_FD1"][li]
    at = z["alpha_pastis_Trap"][li]
    r = D1 - dt * (T0 @ a1)
    s = D1 - 0.5 * dt * ((T0 + T1) @ at)
    pairs = rc.pairs
    ys = {("drift", "FD1"): D1 / dt, ("drift", "Trap"): D1 / dt,
          ("drift", "FD2"): (4 * D1 - D2) / (2 * dt),
          ("diff", "FD1"): pair_products(D1, pairs) / (2 * dt),
          ("diff", "FD2"): (4 * pair_products(D1, pairs) - pair_products(D2, pairs)) / (4 * dt),
          ("diff", "DS"): pair_products(r, pairs) / (2 * dt),
          ("diff", "Trap"): pair_products(s, pairs) / dt}
    full = fit_pastis.full_sums(z, li)
    assert full["nrows"] == D1.shape[0]
    from fit_miosr import drift_system, diff_system
    for (target, meth), y in ys.items():
        ysq = pastis.target_sumsq(full, dt, target, meth, "pastis")
        np.testing.assert_allclose(ysq, (y ** 2).sum(0), rtol=1e-9)
        A, B, G = (drift_system(full, dt, meth) if target == "drift"
                   else diff_system(full, dt, meth, "pastis"))
        np.testing.assert_allclose(B, T0.T @ y, rtol=1e-8, atol=1e-8 * np.abs(B).max())
        # s^2 from sums == residual variance of an explicit lstsq on raw rows
        N, n = y.shape[0], T0.shape[1]
        for c in range(y.shape[1]):
            s2 = pastis.noise_var(B[:, c], G, ysq[c], N)
            coef = np.linalg.lstsq(T0, y[:, c], rcond=None)[0]
            s2_raw = np.sum((y[:, c] - T0 @ coef) ** 2) / (N - n)
            np.testing.assert_allclose(s2, s2_raw, rtol=1e-5)
    # drift sanity: s^2 ~ 2 Dbar/dt with Dbar = <dx^2>/(2 dt)
    Dbar = np.mean(D1[:, 0] ** 2) / (2 * dt)
    A, B, G = drift_system(full, dt, "FD1")
    s2 = pastis.noise_var(B[:, 0], G, pastis.target_sumsq(full, dt, "drift", "FD1", None)[0],
                          D1.shape[0])
    assert abs(s2 / (2 * Dbar / dt) - 1) < 0.05


def test_path_matches_exhaustive(dw_short):
    cfg, z = dw_short
    full = fit_pastis.full_sums(z, 0)
    from fit_miosr import drift_system
    A, B, G = drift_system(full, float(z["dts"][0]), "FD1")
    b = B[:, 0]
    P = pastis.best_subset_path(A, b, G, kmax=3)
    for k in range(1, 4):
        best = min(ms.objective(A, b, G, ms.restricted_fit(A, b, G, list(S)))
                   for S in itertools.combinations(range(len(b)), k))
        assert P["Q"][k] <= best * (1 + 1e-9) + 1e-9
    assert np.all(np.diff(P["Q"]) <= 1e-9 * P["Q"][0])


def test_pastis_toy_regression():
    rng = np.random.default_rng(1)
    N, p, n_true = 20000, 30, 4
    X = rng.normal(size=(N, p))
    X[:, 1:] += 0.3 * X[:, :1]                     # correlated columns
    c = np.zeros(p)
    c[[0, 3, 7, 12]] = [1.0, -0.5, 0.2, 0.05]
    hits_p, hits_a = 0, 0
    for rep in range(20):
        y = X @ c + rng.normal(size=N)
        G, b = X.T @ X, X.T @ y
        P = pastis.best_subset_path(G, b, G, kmax=8)
        s2 = pastis.noise_var(b, G, float(y @ y), N)
        assert abs(s2 - 1) < 0.05
        cr = pastis.criteria(P["Q"], s2, N, p, p)
        hits_p += cr["PASTIS"] == n_true
        hits_a += cr["AIC"] == n_true
        Q_rss = [np.sum((y - X @ v) ** 2) for v in P["coef"]]
        # Q_k = RSS_k - RSS_full for least squares
        np.testing.assert_allclose(np.array(Q_rss) - np.array(Q_rss).min() + 0,
                                   P["Q"] - P["Q"].min(), rtol=1e-6, atol=1e-6 * N)
    assert hits_p >= 19
    assert hits_a < hits_p


def test_early_stop_same_k(dw_short):
    cfg, z = dw_short
    full = fit_pastis.full_sums(z, 3)
    dt = float(z["dts"][3])
    from fit_miosr import drift_system
    A, B, G = drift_system(full, dt, "Trap")
    ysq = pastis.target_sumsq(full, dt, "drift", "Trap", None)
    a = fit_pastis.fit_column(A, B[:, 0], G, ysq[0], full["nrows"], 15, stop="full")
    b = fit_pastis.fit_column(A, B[:, 0], G, ysq[0], full["nrows"], 15, stop="pastis")
    assert a["crit"]["PASTIS"] == b["crit"]["PASTIS"]
    assert len(b["Q"]) <= len(a["Q"])


def test_robust_stat_reduces_to_Q(dw_short):
    """W_k with H = s^2 G equals Q_k / s^2 (LS and IV), and the saved
    variance Grams are positive definite with H[0, 0] = sum of weights > 0."""
    cfg, z = dw_short
    full = fit_pastis.full_sums(z, 2)
    dt = float(z["dts"][2])
    from fit_miosr import drift_system, diff_system
    for A, B, G in (drift_system(full, dt, "FD1"), drift_system(full, dt, "Trap"),
                    diff_system(full, dt, "Trap", "pastis")):
        P = pastis.best_subset_path(A, B[:, 0], G, kmax=4, H=2.5 * G)
        np.testing.assert_allclose(P["W"], P["Q"] / 2.5, rtol=1e-6, atol=1e-6 * P["Q"][0])
    for key in ("Hd", "Hq", "Hqb"):
        H = full[key][0]
        assert H[0, 0] > 0
        d = 1 / np.sqrt(np.diag(H))
        np.linalg.cholesky(H * d[:, None] * d[None, :])      # positive definite


def test_resume_equals_direct(dw_short):
    cfg, z = dw_short
    full = fit_pastis.full_sums(z, 1)
    from fit_miosr import drift_system
    A, B, G = drift_system(full, float(z["dts"][1]), "FD1")
    P3 = pastis.best_subset_path(A, B[:, 0], G, kmax=3, H=2.0 * G)
    P6 = pastis.best_subset_path(A, B[:, 0], G, kmax=6, H=2.0 * G, resume=P3)
    D6 = pastis.best_subset_path(A, B[:, 0], G, kmax=6, H=2.0 * G)
    np.testing.assert_allclose(P6["Q"], D6["Q"], rtol=1e-7)
    np.testing.assert_allclose(P6["W"], D6["W"], rtol=1e-7)
