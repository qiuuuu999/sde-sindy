"""Tests on the Ornstein-Uhlenbeck process dX = -theta X dt + s dW.

For data sampled exactly from OU at period dt, a = exp(-theta dt), the
population (infinite-data) estimates are known in closed form:
  drift FD1 : (a-1)/dt                 = -(1-exp(-theta dt))/dt
  drift FD2 : -(1-a)(3-a)/(2 dt)
  drift Trap: -2(1-a)/((1+a) dt)       = -(2/dt) tanh(theta dt/2)
  diff  FD1 : const = s^2 (1-a^2)/(4 theta dt),  x^2 coef = (1-a)^2/(2 dt)
  diff  FD2 : const = s^2 (1-a^2)(3-a^2)/(8 theta dt)
Population sums are computed by Gauss-Hermite quadrature (exact for the
polynomial integrands here) and passed through the *same* estimator code that
the streaming pipeline uses.
"""
import copy

import numpy as np
import pytest
from numpy.polynomial.hermite_e import hermegauss

import estimators as est
import pipeline
from systems import SYSTEMS, eval_dict, monomial_exponents, nb_seed, nb_normals, em_ou

THETA, S = 1.0, 0.5
E1 = monomial_exponents(1, 2)          # dictionary [1, x, x^2]
PAIRS = [(0, 0)]


def population_sums(dt, a_fd1=None, a_tr=None, n=12):
    a = np.exp(-THETA * dt)
    v = S**2 / (2 * THETA)              # stationary variance
    q = v * (1 - a**2)                  # one-step innovation variance
    z, w = hermegauss(n)
    w = w / np.sqrt(2 * np.pi)
    Z0, Z1, Z2 = np.meshgrid(z, z, z, indexing="ij")
    W = (w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel()
    X0 = np.sqrt(v) * Z0.ravel()
    X1 = a * X0 + np.sqrt(q) * Z1.ravel()
    X2 = a * X1 + np.sqrt(q) * Z2.ravel()
    T0 = eval_dict(X0[:, None], E1, False)
    T1 = eval_dict(X1[:, None], E1, False)
    D1 = (X1 - X0)[:, None]
    D2 = (X2 - X0)[:, None]
    acc1 = est.pass1_sums(T0, T1, T0, T1, D1, D2, PAIRS, w=W, same_dict=True)
    acc2 = None
    if a_fd1 is not None:
        acc2 = est.pass2_sums(T0, T1, T0, D1, a_fd1, a_tr, dt, PAIRS, w=W)
    return a, acc1, acc2


def population_estimates(dt):
    a, acc1, _ = population_sums(dt)
    dr = est.estimate_drift(acc1, dt, lam=0.0)
    _, acc1, acc2 = population_sums(dt, dr["FD1"], dr["Trap"])
    df = est.estimate_diffusion(acc1, acc2, dt, lam=0.0)
    return a, dr, df


@pytest.mark.parametrize("dt", [0.05, 0.2, 0.5, 1.0])
def test_population_drift_matches_closed_form(dt):
    a, dr, _ = population_estimates(dt)
    expect = {"FD1": (a - 1) / dt,
              "FD2": -(1 - a) * (3 - a) / (2 * dt),
              "Trap": -2 * (1 - a) / ((1 + a) * dt)}
    for m, e in expect.items():
        coef = dr[m][:, 0]
        assert coef[1] == pytest.approx(e, rel=1e-10, abs=1e-12), m
        assert abs(coef[0]) < 1e-10 and abs(coef[2]) < 1e-10, m
    # FD1 is exactly (1 - exp(-theta dt))/dt in the -x direction
    assert dr["FD1"][1, 0] == pytest.approx(-(1 - np.exp(-THETA * dt)) / dt, rel=1e-12)


@pytest.mark.parametrize("dt", [0.05, 0.5])
def test_population_diffusion_matches_closed_form(dt):
    a, _, df = population_estimates(dt)
    c1 = S**2 * (1 - a**2) / (4 * THETA * dt)
    x21 = (1 - a) ** 2 / (2 * dt)
    c2 = S**2 * (1 - a**2) * (3 - a**2) / (8 * THETA * dt)
    assert df["FD1"][0, 0] == pytest.approx(c1, rel=1e-10)
    assert df["FD1"][2, 0] == pytest.approx(x21, rel=1e-9)
    assert df["FD2"][0, 0] == pytest.approx(c2, rel=1e-10)


def _slope(dts, errs):
    return np.polyfit(np.log(dts), np.log(errs), 1)[0]


def test_population_orders():
    dts = np.array([0.0125, 0.025, 0.05, 0.1])
    true_drift = np.array([0.0, -THETA, 0.0])
    true_diff = np.array([S**2 / 2, 0.0, 0.0])
    ed = {m: [] for m in est.DRIFT_METHODS}
    es = {m: [] for m in est.DIFF_METHODS}
    for dt in dts:
        _, dr, df = population_estimates(dt)
        for m in ed:
            ed[m].append(np.linalg.norm(dr[m][:, 0] - true_drift))
        for m in es:
            es[m].append(np.linalg.norm(df[m][:, 0] - true_diff))
    slopes = {("drift", m): _slope(dts, e) for m, e in ed.items()}
    slopes.update({("diff", m): _slope(dts, e) for m, e in es.items()})
    print(slopes)
    expected = {("drift", "FD1"): 1, ("drift", "FD2"): 2, ("drift", "Trap"): 2,
                ("diff", "FD1"): 1, ("diff", "DS"): 1, ("diff", "FD2"): 2, ("diff", "Trap"): 2}
    for k, p in expected.items():
        assert slopes[k] == pytest.approx(p, abs=0.08), (k, slopes[k])
    # paper: trapezoid drift leading constant is 1/4 of FD2's (1/12 vs 1/3)
    r = ed["Trap"][0] / ed["FD2"][0]
    assert r == pytest.approx(0.25, rel=0.05)


def test_streaming_equals_bruteforce(monkeypatch):
    """Chunked streaming sums (with tiny chunks, so many boundaries and
    checkpoint splits) must equal estimates computed from the stored path."""
    cfg = copy.copy(SYSTEMS["ou"])
    cfg.T = 60.0
    cfg.T_checkpoints = [7.3, 20.0, 60.0]
    cfg.ms = np.array([7, 20, 50])
    cfg.fixed_drift_m = 20
    cfg.fixed_diff_m = 50
    monkeypatch.setattr(pipeline, "CHUNK", 997)
    out = pipeline.run_trajectory(cfg, 3)

    nb_seed(cfg.seed_base + 3)
    x = nb_normals(1)
    L = int(round(cfg.T / cfg.h))
    path = np.empty((L + 1, 1))
    path[0] = x
    em_ou(x, L, cfg.h, path[1:])

    def brute(m, upto=L):
        Xs = path[: upto + 1 : m]
        T = eval_dict(Xs, cfg.drift_E, False)
        D1 = Xs[1:-1] - Xs[:-2]
        D2 = Xs[2:] - Xs[:-2]
        acc1 = est.pass1_sums(T[:-2], T[1:-1], T[:-2], T[1:-1], D1, D2, cfg.pairs, same_dict=True)
        dt = m * cfg.h
        dr = est.estimate_drift(acc1, dt, 0.0)
        acc2 = est.pass2_sums(T[:-2], T[1:-1], T[:-2], D1, dr["FD1"], dr["Trap"], dt, cfg.pairs)
        return dr, est.estimate_diffusion(acc1, acc2, dt, 0.0)

    for li, m in enumerate(cfg.ms):
        dr, df = brute(int(m))
        for meth in est.DRIFT_METHODS:
            np.testing.assert_allclose(out[f"drift__main__{meth}"][li], dr[meth], rtol=1e-9, atol=1e-12)
        for meth in est.DIFF_METHODS:
            np.testing.assert_allclose(out[f"diff__main__{meth}"][li], df[meth], rtol=1e-9, atol=1e-12)
    # T-checkpoint estimates == estimates from the path truncated at the checkpoint
    for c, Tc in enumerate(cfg.T_checkpoints):
        upto = int(round(Tc / cfg.h))
        dr, _ = brute(20, upto)
        _, df = brute(50, upto)
        for meth in est.DRIFT_METHODS:
            np.testing.assert_allclose(out[f"driftT__main__{meth}"][c], dr[meth], rtol=1e-9, atol=1e-12)
        for meth in est.DIFF_METHODS:
            np.testing.assert_allclose(out[f"diffT__main__{meth}"][c], df[meth], rtol=1e-9, atol=1e-12)


def test_em_ou_end_to_end_expectation():
    """Full pipeline on Euler-Maruyama OU data.  EM-OU sampled every m steps is
    exactly AR(1) with a = (1 - theta h)^m, i.e. an exact OU with
    theta_eff = -log(1 - theta h)/h, so the closed forms above apply with that a.
    Mean over trajectories must match within 4 standard errors, and the
    estimators must be distinguishable."""
    cfg = copy.copy(SYSTEMS["ou"])
    cfg.T = 4000.0
    cfg.ms = np.array([100, 200, 400])          # dt = 0.1, 0.2, 0.4
    cfg.T_checkpoints = []
    cfg.fixed_drift_m = cfg.fixed_diff_m = 100
    outs = [pipeline.run_trajectory(cfg, i) for i in range(16)]
    h = cfg.h
    for li, m in enumerate(cfg.ms):
        dt = m * h
        a = (1 - THETA * h) ** m
        expect = {"FD1": (a - 1) / dt,
                  "FD2": -(1 - a) * (3 - a) / (2 * dt),
                  "Trap": -2 * (1 - a) / ((1 + a) * dt)}
        for meth, e in expect.items():
            vals = np.array([o[f"drift__main__{meth}"][li][1, 0] for o in outs])
            se = vals.std(ddof=1) / np.sqrt(len(vals))
            assert abs(vals.mean() - e) < 4 * se + 1e-12, (dt, meth, vals.mean(), e, se)
        # at dt=0.4 the three expectations differ by >> standard error
        if m == 400:
            v1 = np.mean([o["drift__main__FD1"][li][1, 0] for o in outs])
            vt = np.mean([o["drift__main__Trap"][li][1, 0] for o in outs])
            theta_eff = -np.log(1 - THETA * h) / h
            assert abs(vt + theta_eff) < 0.25 * abs(v1 + theta_eff)
