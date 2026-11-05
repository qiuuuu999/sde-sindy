"""Oct 26: explain results/weakform/calibration_weighted.md (one trajectory, id 459).

For each (system, dt) and diffusion estimator, the whitened residual of the TRUE model per
row ("true", should be ~1) is recomputed under
  run     : the pilot the main run uses (WF2 pilot for DW / VdP, trapezoid pilot for Lorenz)
  wf2     : the WF2 pilot (what calibration_weighted.md used for every system)
  oracle  : C built from the true a and b (no pilot error)
and, under the oracle C, after subtracting the theory bias rows sum_n K(X_n) delta(X_n):
  WF1 : delta = dt B1 (+ dt^2 B2)        (FD1 bias, src/theory.py)
  WDS : delta = dt (B1 - b b^T / 2)       (drift-subtracted: the b b^T part cancels)
  WF2 : delta = -2 dt^2 B2                (Richardson removes dt B1)
  WTr : no correction (O(dt^2) only; not available in closed form)
"pred" = delta^T C^-1 delta / K is the excess the bias alone predicts.
B2 is only computed for the polynomial systems (DW, VdP).
Also reports the pilot's mean Sigma_ii over the data / the true mean.

  python weakform_calibration_explain.py [--md-only] -> results/weakform/calibration_explained.csv / .md
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
import numpy as np
import pandas as pd
import sympy as sp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import weakform as wf  # noqa: E402
import theory  # noqa: E402
from systems import SYSTEMS  # noqa: E402
from pipeline_sums import _restrict_cfg  # noqa: E402
from truth import true_drift, true_diffusion  # noqa: E402
from run_weakform import get_grid  # noqa: E402
from make_tables_pastis import col_names  # noqa: E402

OUT = os.path.join(HERE, "results", "weakform", "calibration_explained")
CASES = [("double_well", 459, [0, 7]), ("vdp", 459, [0, 10]), ("lorenz", 459, [0, 10])]


def quad(C, r):
    L = np.linalg.cholesky(C + 1e-12 * np.diag(np.diag(C)))
    w = np.linalg.solve(L, r)
    return float(w @ w) / len(r)


def bias_funcs(system, cfg):
    X, Sig, Bs, b, _ = theory.fd1_bias(system, order=1 if system == "lorenz" else 2)
    bb = b * b.T / 2
    f = {}
    for c, (i, j) in enumerate(cfg.pairs):
        f[("B1", c)] = theory.lambdify(Bs[0][i, j], X)
        f[("DS", c)] = theory.lambdify(sp.expand(Bs[0][i, j] - bb[i, j]), X)
        if len(Bs) > 1:
            f[("B2", c)] = theory.lambdify(Bs[1][i, j], X)
    return f


def bias_rows(L, f):
    out = {}
    for i0, X0, X1, X2, Xm in L.chunks():
        K = L.grid.eval(X0)
        for k, g in f.items():
            v = K.T @ g(X0)
            out[k] = out[k] + v if k in out else v
    return out


def main():
    rows, pil = [], []
    for system, traj, levels in CASES:
        cfg = _restrict_cfg(SYSTEMS[system])
        grid = get_grid(system, "main")
        T = {"drift": true_drift(system, cfg.drift_E), "diff": true_diffusion(system, cfg.diff_E, cfg.pairs)}
        f = bias_funcs(system, cfg)
        cn = col_names(system, "diff")
        for li, S in zip(levels, wf.simulate_levels(cfg, traj, levels=levels)):
            dt = float(cfg.dts[li])
            Ld = wf.LevelData(S, dt, cfg, grid)
            R = wf.rows_pass1(Ld)
            R.update(wf.rows_pass2(Ld, T["drift"], T["drift"]))   # WDS / WTr with the TRUE drift
            p_wf2 = wf.pilot_fit(R, dt, cfg)
            p_run = wf.pilot_fit_trap(Ld, R, dt, cfg) if wf.PILOT.get(system) == "trap" else p_wf2
            p_or = {"alpha": T["drift"], "beta": T["diff"], "floor": np.full(cfg.d, 1e-12)}
            Cs = {k: wf.rows_cov(Ld, p) for k, p in (("run", p_run), ("wf2", p_wf2), ("oracle", p_or))}
            D = bias_rows(Ld, f)
            Phm = R["Phisum"] / R["N"]
            for name, p in (("wf2", p_wf2), ("run", p_run)):
                for i in range(cfg.d):
                    c = cfg.pairs.index((i, i))
                    pil.append(dict(system=system, dt=dt, pilot=name, col=cn[c],
                                    ratio=float(Phm @ p["beta"][:, c]) / float(Phm @ T["diff"][:, c])))
            for m in wf.DIFF_METHODS:
                A, B = wf.systems_of(R, dt, "diff", m)
                for c in range(B.shape[1]):
                    r = B[:, c] - A @ T["diff"][:, c]
                    q = {k: quad(wf.cov_of({**R, **C}, dt, "diff", m, c), r) for k, C in Cs.items()}
                    Co = wf.cov_of({**R, **Cs["oracle"]}, dt, "diff", m, c)
                    delta = None
                    if m == "WF1":
                        delta = dt * D[("B1", c)] + (dt ** 2 * D[("B2", c)] if ("B2", c) in D else 0)
                    elif m == "WDS":
                        delta = dt * D[("DS", c)]
                    elif m == "WF2" and ("B2", c) in D:
                        delta = -2 * dt ** 2 * D[("B2", c)]
                    rows.append(dict(system=system, dt=dt, estimator=m, col=cn[c], K=len(r),
                                     true_run=q["run"], true_wf2=q["wf2"], true_oracle=q["oracle"],
                                     oracle_minus_bias=np.nan if delta is None else quad(Co, r - delta),
                                     pred_bias_excess=np.nan if delta is None else quad(Co, delta)))
            print(system, dt, flush=True)
    df, dp = pd.DataFrame(rows), pd.DataFrame(pil)
    df.to_csv(OUT + ".csv", index=False)
    dp.to_csv(OUT + "_pilot.csv", index=False)
    write_md(df, dp)


def write_md(df, dp):
    g = lambda v: "–" if not np.isfinite(v) else f"{v:.3g}"   # noqa: E731
    lines = ["# Calibration of the weighted-PASTIS row covariance, explained (trajectory 459)", "",
             "Diffusion rows. Whitened residual of the TRUE model per row (≈ 1 if C is right and the "
             "estimator unbiased). WDS / WTr use the true drift here. run = pilot used by the main run "
             "(WF2 for DW / VdP, trapezoid for Lorenz); wf2 = WF2 pilot (as in calibration_weighted.md); "
             "oracle = C from the true a, b; oracle − bias = after subtracting the theory bias rows; "
             "pred = excess predicted by the bias alone.", "",
             "| system | Δt | est. | col | run | wf2 | oracle | oracle − bias | pred |", "|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        lines.append(f"| {r.system} | {r.dt:g} | {r.estimator} | {r.col} | {g(r.true_run)} | {g(r.true_wf2)} | "
                     f"{g(r.true_oracle)} | {g(r.oracle_minus_bias)} | {g(r.pred_bias_excess)} |")
    lines += ["", "## Pilot mean Σ_ii over the data / true mean", "", "| system | Δt | pilot | col | ratio |",
              "|---|---|---|---|---|"]
    for r in dp.itertuples():
        lines.append(f"| {r.system} | {r.dt:g} | {r.pilot} | {r.col} | {r.ratio:.3g} |")
    with open(OUT + ".md", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if "--md-only" in sys.argv:       # rebuild the markdown from the saved csv files
        write_md(pd.read_csv(OUT + ".csv"), pd.read_csv(OUT + "_pilot.csv"))
    else:
        main()
