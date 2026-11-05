"""Phase 3: direct look at hypothesis A in the strong form (double well).

For each strong diffusion estimator, the per-point target y_n and its expected
value from the TRUE model, binned in x = X_n:
  FD1  y = dX^2 / (2 dt)                       E ~ Sigma(X_n)
  FD2  y = (4 dX^2 - (X_{n+2} - X_n)^2) / (4 dt) E ~ Sigma(X_n)
  DS   y = r^2 / (2 dt), r = dX - dt b(X_n)     E ~ Sigma(X_n)
  Trap y = s^2 / (2 dt), s = dX - dt/2 (b(X_n) + b(X_{n+1}))   E ~ (Sigma(X_n) + Sigma(X_{n+1})) / 2
(Trap is halved so that all four estimate Sigma; b = the trajectory's strong PASTIS
FD1 / Trap drift, as in the Oct 19 sums.)  e_n = y_n - E_n.  Per bin:
  var      = Var(e_n)                               (per-point noise)
  longrun  = Var(e_n) + 2 Cov(e_n, e_{n+1})         (what a sum over n with a smooth
             weight sees: consecutive FD2 / Trap targets share an increment)
  mean     = mean(e_n)                              (bias, incl. O(dt) terms)
and the ratio of var / longrun to FD1's in the same bin.

Output: results/weakform/phase3_noise_double_well.csv / .md, figures/weakform/phase3_noise.png
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import weakform as wf  # noqa: E402
from systems import SYSTEMS, eval_dict  # noqa: E402
from pipeline_sums import _restrict_cfg  # noqa: E402
from truth import true_diffusion  # noqa: E402
from run_weakform import resample_trajs  # noqa: E402

RES = os.path.join(HERE, "results", "weakform")
FIG = os.path.join(HERE, "figures", "weakform")
EDGES = np.concatenate([[-np.inf], np.arange(-3.25, 3.26, 0.5), [np.inf]])
LEVELS = (0, 7, 12)            # dt = 0.002, 0.02, 0.1
NTRAJ = 10


def main():
    system = "double_well"
    cfg = _restrict_cfg(SYSTEMS[system])
    Sig = true_diffusion(system, cfg.diff_E, cfg.pairs)[:, 0]
    trajs = resample_trajs(NTRAJ)
    acc = {}
    for t in trajs:
        z = np.load(os.path.join(HERE, "results", "sums", "pastis", system, f"traj_{t:04d}.npz"))
        for li, S in zip(LEVELS, wf.simulate_levels(cfg, t, levels=list(LEVELS))):
            dt = float(cfg.dts[li])
            x0, x1, x2 = S[:-2, 0], S[1:-1, 0], S[2:, 0]
            P0 = eval_dict(S[:-2].copy(), cfg.diff_E, False)
            P1 = eval_dict(S[1:-1].copy(), cfg.diff_E, False)
            s0, s1 = P0 @ Sig, P1 @ Sig
            b0 = P0 @ z["alpha_pastis_FD1"][li][:, 0]
            bt0, bt1 = P0 @ z["alpha_pastis_Trap"][li][:, 0], P1 @ z["alpha_pastis_Trap"][li][:, 0]
            d1, d2 = x1 - x0, x2 - x0
            r = d1 - dt * b0
            s = d1 - 0.5 * dt * (bt0 + bt1)
            E = {"FD1": d1 ** 2 / (2 * dt) - s0,
                 "FD2": (4 * d1 ** 2 - d2 ** 2) / (4 * dt) - s0,
                 "DS": r ** 2 / (2 * dt) - s0,
                 "Trap": s ** 2 / (2 * dt) - 0.5 * (s0 + s1)}
            b = np.digitize(x0, EDGES) - 1
            for meth, e in E.items():
                e_next = np.concatenate([e[1:], [np.nan]])
                for k in range(len(EDGES) - 1):
                    m = b == k
                    key = (li, meth, k)
                    a = acc.setdefault(key, np.zeros(6))
                    en = e_next[m]
                    ok = np.isfinite(en)
                    a += [m.sum(), e[m].sum(), (e[m] ** 2).sum(), (e[m][ok] * en[ok]).sum(),
                          en[ok].sum(), ok.sum()]
    rows = []
    for (li, meth, k), (n, s1_, s2_, c_, sn, nn) in acc.items():
        if n < 50:
            continue
        mean = s1_ / n
        var = s2_ / n - mean ** 2
        cov1 = c_ / nn - mean * (sn / nn)
        lo, hi = EDGES[k], EDGES[k + 1]
        rows.append(dict(dt=float(cfg.dts[li]), estimator=meth, bin_lo=lo, bin_hi=hi,
                         x_mid=(np.clip(lo, -3.75, None) + np.clip(hi, None, 3.75)) / 2,
                         n=int(n), mean=mean, var=var, longrun=var + 2 * cov1))
    df = pd.DataFrame(rows)
    base = df[df.estimator == "FD1"].set_index(["dt", "bin_lo"])
    df["var_ratio_FD1"] = [r.var / base.loc[(r.dt, r.bin_lo), "var"] for r in df.itertuples()]
    df["longrun_ratio_FD1"] = [r.longrun / base.loc[(r.dt, r.bin_lo), "longrun"] for r in df.itertuples()]
    os.makedirs(RES, exist_ok=True)
    df.to_csv(os.path.join(RES, "phase3_noise_double_well.csv"), index=False)

    lines = [f"# Phase 3: noise of the strong-form diffusion targets, double well ({NTRAJ} resample trajectories)", "",
             "Per-point target minus its true-model expectation, in bins of x = X_n. "
             "var = per-point variance; longrun = var + 2 lag-1 covariance (what a sum over n sees). "
             "Ratios are to FD1 in the same bin and Δt.", ""]
    for dt, g in df.groupby("dt"):
        lines += [f"## Δt = {dt:g}", "",
                  "| x bin | n | FD1 var | FD2 / FD1 var | DS / FD1 | Trap / FD1 | FD2 / FD1 longrun | Trap / FD1 longrun | FD1 mean (bias) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for lo, gg in g.groupby("bin_lo", sort=True):
            q = gg.set_index("estimator")
            hi = q.bin_hi.iloc[0]
            lab = f"[{lo:g}, {hi:g})".replace("-inf", "−∞").replace("inf", "∞")
            lines.append(f"| {lab} | {int(q.loc['FD1', 'n'])} | {q.loc['FD1', 'var']:.3g} | "
                         f"{q.loc['FD2', 'var_ratio_FD1']:.2f} | {q.loc['DS', 'var_ratio_FD1']:.2f} | "
                         f"{q.loc['Trap', 'var_ratio_FD1']:.2f} | {q.loc['FD2', 'longrun_ratio_FD1']:.2f} | "
                         f"{q.loc['Trap', 'longrun_ratio_FD1']:.2f} | {q.loc['FD1', 'mean']:+.3g} |")
        lines.append("")
    with open(os.path.join(RES, "phase3_noise_double_well.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"FD1": "#1f77b4", "FD2": "#d62728", "DS": "#9467bd", "Trap": "#2ca02c"}
    mk = {"FD1": "o", "FD2": "s", "DS": "^", "Trap": "D"}
    dts = sorted(df.dt.unique())
    fig, axs = plt.subplots(2, len(dts), figsize=(4.2 * len(dts), 7), sharex=True)
    for j, dt in enumerate(dts):
        g = df[df.dt == dt]
        for meth in ("FD1", "FD2", "DS", "Trap"):
            q = g[g.estimator == meth].sort_values("x_mid")
            axs[0, j].semilogy(q.x_mid, q["var"], marker=mk[meth], color=col[meth], label=meth)
            axs[1, j].plot(q.x_mid, q.longrun_ratio_FD1, marker=mk[meth], color=col[meth], label=meth)
        axs[0, j].set_title(f"Δt = {dt:g}")
        axs[0, j].set_ylabel("per-point variance of the diffusion target")
        axs[1, j].set_ylabel("long-run variance / FD1's")
        axs[1, j].set_xlabel("x")
        axs[1, j].axhline(1, color="0.5", lw=0.8, ls=":")
        for a in axs[:, j]:
            a.grid(alpha=0.3)
    axs[0, 0].legend()
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "phase3_noise.png"), dpi=130)


if __name__ == "__main__":
    main()
