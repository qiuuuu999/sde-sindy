"""Oct 25 diagnosis of weighted PASTIS: calibration of the row covariance.

For one trajectory per system at its finest dt (and one coarser dt): build the
rows and the pilot row covariance C exactly as in the run, then report, per
estimator and column,
  true  = (B - A c_true)^T C^-1 (B - A c_true) / K     whitened residual variance of the TRUE model
  full  = min_c (B - A c)^T C^-1 (B - A c) / (K - p)   same for the full-library GLS fit
Both should be ~1 if C is right and the estimator is unbiased.  true >> 1 with
full ~ 1 means bias that the dictionary can absorb; both >> 1 means either C is
underestimated or the bias lies outside the dictionary.
WDS / WTr are fed the strong PASTIS FD1 / Trap drift of the same trajectory.

  python weakform_calibration.py   ->  results/weakform/calibration_weighted.csv / .md
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import weakform as wf  # noqa: E402
from systems import SYSTEMS  # noqa: E402
from pipeline_sums import _restrict_cfg  # noqa: E402
from truth import true_drift, true_diffusion  # noqa: E402
from run_weakform import get_grid  # noqa: E402
from make_tables_pastis import col_names  # noqa: E402

CASES = [("double_well", 459, [0, 7]), ("vdp", 459, [0, 10]), ("lorenz", 459, [0, 10])]


def quad(C, r):
    L = np.linalg.cholesky(C + 1e-12 * np.diag(np.diag(C)))
    w = np.linalg.solve(L, r)
    return float(w @ w), L


def main():
    rows = []
    for system, traj, levels in CASES:
        cfg = _restrict_cfg(SYSTEMS[system])
        grid = get_grid(system, "main")
        z = np.load(os.path.join(HERE, "results", "sums", "pastis", system, f"traj_{traj:04d}.npz"))
        T = {"drift": true_drift(system, cfg.drift_E), "diff": true_diffusion(system, cfg.diff_E, cfg.pairs)}
        for li, S in zip(levels, wf.simulate_levels(cfg, traj, levels=levels)):
            dt = float(cfg.dts[li])
            Ld = wf.LevelData(S, dt, cfg, grid)
            R = wf.rows_pass1(Ld)
            R.update(wf.rows_cov(Ld, wf.pilot_fit(R, dt, cfg)))
            R.update(wf.rows_pass2(Ld, z["alpha_pastis_FD1"][li], z["alpha_pastis_Trap"][li]))
            for target, meths in (("drift", wf.DRIFT_METHODS), ("diff", wf.DIFF_METHODS)):
                cn = col_names(system, target)
                for m in meths:
                    A, B = wf.systems_of(R, dt, target, m)
                    K, p = A.shape
                    for c in range(B.shape[1]):
                        C = wf.cov_of(R, dt, target, m, c)
                        qt, L = quad(C, B[:, c] - A @ T[target][:, c])
                        Aw, bw = np.linalg.solve(L, A), np.linalg.solve(L, B[:, c])
                        res = bw - Aw @ np.linalg.lstsq(Aw, bw, rcond=None)[0]
                        rows.append(dict(system=system, dt=dt, target=target, estimator=m, col=cn[c],
                                         K=K, p=p, true_per_row=qt / K, full_per_dof=float(res @ res) / (K - p)))
            print(system, dt, flush=True)
    df = pd.DataFrame(rows)
    out = os.path.join(HERE, "results", "weakform", "calibration_weighted")
    df.to_csv(out + ".csv", index=False)
    lines = ["# Calibration of the weighted-PASTIS row covariance (one trajectory, id 459)", "",
             "true = whitened residual of the TRUE model per row; full = whitened residual of the full-library GLS fit per degree of freedom. "
             "Both ≈ 1 when the covariance is right and the estimator is unbiased in the dictionary.", ""]
    for (s, dt), g in df.groupby(["system", "dt"], sort=False):
        lines += [f"## {s}, Δt = {dt:g}", "", "| target | estimator | " + " | ".join(g.col.unique()) + " |",
                  "|---|---|" + "---|" * g.col.nunique()]
        for (t, m), gg in g.groupby(["target", "estimator"], sort=False):
            lines.append(f"| {t} | {m} | " + " | ".join(f"{a:.3g} / {b:.3g}" for a, b in zip(gg.true_per_row, gg.full_per_dof)) + " |")
        lines.append("")
    with open(out + ".md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
