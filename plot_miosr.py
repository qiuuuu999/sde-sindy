"""Plots (a) term-selection rates and (b) coefficient error, MIOSR vs STLSQ,
from results/miosr/<tag>_<system>_pool<P>_scores.csv (made by fit_sums.py).

  python plot_miosr.py --system double_well --tag full [--pool 1]

(a) for each estimator and dt: % of resamples with exactly the true terms,
    with >= 1 extra term, with >= 1 missing term (extra and missing can both
    happen, so the three need not sum to 100%).
(b) relative coefficient error ||c_hat - c_true|| / ||c_true|| per resample:
    median and 25-75% band.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from plots import STYLE, ORDER  # noqa: E402  (also sets the shared rcParams)

SOLVER_LS = {"MIOSR": "-", "STLSQ": (0, (4, 3))}
ROWS = [("exact", "exactly the true terms"), ("extra", "≥1 extra term"),
        ("missing", "≥1 missing term")]


def rates(df):
    return (df.groupby(["solver", "target", "method", "dt"])
              .agg(exact=("exact", "mean"), extra=("n_extra", lambda x: np.mean(x > 0)),
                   missing=("n_missing", lambda x: np.mean(x > 0)), n=("exact", "size"),
                   err_med=("rel_coef_err", "median"),
                   err_lo=("rel_coef_err", lambda x: np.quantile(x, 0.25)),
                   err_hi=("rel_coef_err", lambda x: np.quantile(x, 0.75)))
              .reset_index())


def plot_selection(r, system, target, path):
    meths = [m for m in ORDER if m in set(r[r.target == target].method)]
    fig, axs = plt.subplots(3, len(meths), figsize=(2.9 * len(meths), 6.6),
                            sharex=True, sharey=True, constrained_layout=True)
    for j, m in enumerate(meths):
        for i, (col, lab) in enumerate(ROWS):
            ax = axs[i, j]
            for solver, ls in SOLVER_LS.items():
                h = r[(r.target == target) & (r.method == m) & (r.solver == solver)].sort_values("dt")
                ax.plot(h.dt, 100 * h[col], color=STYLE[m]["color"], ls=ls,
                        marker=STYLE[m]["marker"] if solver == "MIOSR" else None, label=solver)
            ax.set(xscale="log", ylim=(-4, 104))
            if i == 0:
                ax.set_title(STYLE[m]["label"])
            if j == 0:
                ax.set_ylabel(f"% resamples\n{lab}")
            if i == 2:
                ax.set_xlabel(r"$\Delta t$")
    n = int(r.n.max())
    fig.suptitle(f"{system} {target}: term selection over {n} resamples "
                 f"(solid = MIOSR + CV, dashed = STLSQ)", x=0.01, ha="left", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_coef_error(r, system, path):
    targets = [t for t in ("drift", "diff") if t in set(r.target)]
    fig, axs = plt.subplots(1, len(targets), figsize=(5.4 * len(targets), 3.9),
                            constrained_layout=True)
    for ax, target in zip(np.atleast_1d(axs), targets):
        for m in [m for m in ORDER if m in set(r[r.target == target].method)]:
            for solver, ls in SOLVER_LS.items():
                h = r[(r.target == target) & (r.method == m) & (r.solver == solver)].sort_values("dt")
                ax.plot(h.dt, h.err_med, color=STYLE[m]["color"], ls=ls,
                        marker=STYLE[m]["marker"] if solver == "MIOSR" else None,
                        label=f"{STYLE[m]['label']} ({solver})")
                if solver == "MIOSR":
                    ax.fill_between(h.dt, h.err_lo, h.err_hi, color=STYLE[m]["color"],
                                    alpha=0.12, lw=0)
        ax.set(xscale="log", yscale="log", xlabel=r"$\Delta t$",
               ylabel=r"$\|\hat c - c\|\,/\,\|c\|$",
               title=f"{'Drift' if target == 'drift' else 'Diffusion'} coefficient error")
        ax.legend(fontsize=7.5, ncol=2)
    fig.suptitle(f"{system}: relative coefficient error per resample, median "
                 f"(band: MIOSR 25–75%)", x=0.01, ha="left", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--pool", type=int, default=1)
    a = ap.parse_args()
    base = os.path.join(HERE, "results", "miosr", f"{a.tag}_{a.system}_pool{a.pool}")
    r = rates(pd.read_csv(base + "_scores.csv"))
    r.to_csv(base + "_rates.csv", index=False)
    out = os.path.join(HERE, "figures", "miosr")
    os.makedirs(out, exist_ok=True)
    for t in ("drift", "diff"):
        plot_selection(r, a.system, t, os.path.join(out, f"{a.tag}_{a.system}_selection_{t}.png"))
    plot_coef_error(r, a.system, os.path.join(out, f"{a.tag}_{a.system}_coef_error.png"))
    print("wrote", out)


if __name__ == "__main__":
    main()
