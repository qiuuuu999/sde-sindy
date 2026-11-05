"""Figures for the Oct 19 PASTIS run (no STLSQ).

  python plot_pastis.py [--tag pastis] [--systems double_well vdp lorenz]

Per system:
  <prefix>_selection_{drift,diff}.png  % exact / >= 1 extra / >= 1 missing vs dt;
                                       solid = PASTIS, dashed = CV (Oct 13; DW, VdP),
                                       dotted = PASTIS_rob
  <prefix>_coef_error.png              median relative coefficient error vs dt
  <prefix>_k_vs_dt.png                 mean number of selected terms (summed over
                                       columns) vs dt for every rule
Same style as plot_miosr.py (colour = estimator).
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
from plots import STYLE, ORDER  # noqa: E402
from plot_miosr import rates, ROWS  # noqa: E402

RES = os.path.join(HERE, "results")
RULE_LS = {"PASTIS": "-", "CV": (0, (4, 3)), "PASTIS_rob": (0, (1, 1.5))}
RULE_LABEL = {"PASTIS": "PASTIS", "CV": "CV (Oct 13)", "PASTIS_rob": "PASTIS-robust"}
K_RULES = [("CV", "#0b0b0b", (0, (4, 3))), ("PASTIS", "#2a78d6", "-"),
           ("PASTIS_p01", "#7fb2ee", "-"), ("PASTIS_col", "#1d4f91", (0, (2, 1))),
           ("PASTIS_rob", "#1baf7a", "-"), ("BIC", "#eda100", "-"),
           ("AIC", "#d9442b", "-"), ("DG_jump", "#8a8984", (0, (1, 1.5))),
           ("DG_BIC", "#eda100", (0, (1, 1.5))), ("DG_AIC", "#d9442b", (0, (1, 1.5)))]


def prefix(tag, system):
    return system if tag == "pastis" else f"{tag}_{system}"


def load_scores(system, tag, with_cv=True):
    """All rules in one table, column 'solver' = rule name (for plot_miosr.rates)."""
    f = os.path.join(RES, "pastis", f"{prefix(tag, system)}_scores.csv")
    df = pd.read_csv(f).rename(columns={"criterion": "solver"})
    if with_cv and tag == "pastis":
        f = os.path.join(RES, "miosr", f"full_{system}_pool1_scores.csv")
        if os.path.exists(f):
            cv = pd.read_csv(f)
            cv = cv[cv.solver == "MIOSR"].assign(solver="CV")
            df = pd.concat([df, cv], ignore_index=True)
    return df


def plot_selection(r, system, target, path, rules=("PASTIS", "CV", "PASTIS_rob")):
    meths = [m for m in ORDER if m in set(r[r.target == target].method)]
    rules = [x for x in rules if x in set(r.solver)]
    fig, axs = plt.subplots(3, len(meths), figsize=(2.9 * len(meths), 6.6),
                            sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    for j, m in enumerate(meths):
        for i, (col, lab) in enumerate(ROWS):
            ax = axs[i, j]
            for rule in rules:
                h = r[(r.target == target) & (r.method == m) & (r.solver == rule)].sort_values("dt")
                ax.plot(h.dt, 100 * h[col], color=STYLE[m]["color"], ls=RULE_LS[rule],
                        marker=STYLE[m]["marker"] if rule == "PASTIS" else None,
                        label=RULE_LABEL[rule])
            ax.set(xscale="log", ylim=(-4, 104))
            if i == 0:
                ax.set_title(STYLE[m]["label"])
            if j == 0:
                ax.set_ylabel(f"% resamples\n{lab}")
            if i == 2:
                ax.set_xlabel(r"$\Delta t$")
    axs[0, 0].legend(fontsize=7.5, loc="best")
    n = int(r.n.max())
    fig.suptitle(f"{system} {'drift' if target == 'drift' else 'diffusion'}: term selection "
                 f"over {n} resamples", x=0.01, ha="left", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_coef_error(r, system, path, rules=("PASTIS", "CV", "PASTIS_rob")):
    targets = [t for t in ("drift", "diff") if t in set(r.target)]
    rules = [x for x in rules if x in set(r.solver)]
    fig, axs = plt.subplots(1, len(targets), figsize=(5.4 * len(targets), 3.9),
                            constrained_layout=True, squeeze=False)
    for ax, target in zip(axs[0], targets):
        for m in [m for m in ORDER if m in set(r[r.target == target].method)]:
            for rule in rules:
                h = r[(r.target == target) & (r.method == m) & (r.solver == rule)].sort_values("dt")
                ax.plot(h.dt, h.err_med, color=STYLE[m]["color"], ls=RULE_LS[rule],
                        marker=STYLE[m]["marker"] if rule == "PASTIS" else None,
                        label=f"{STYLE[m]['label']} ({RULE_LABEL[rule]})")
                if rule == "PASTIS":
                    ax.fill_between(h.dt, h.err_lo, h.err_hi, color=STYLE[m]["color"],
                                    alpha=0.12, lw=0)
        ax.set(xscale="log", yscale="log", xlabel=r"$\Delta t$",
               ylabel=r"$\|\hat c - c\|\,/\,\|c\|$",
               title=f"{'Drift' if target == 'drift' else 'Diffusion'} coefficient error")
        ax.legend(fontsize=6.5, ncol=2)
    fig.suptitle(f"{system}: relative coefficient error per resample, median "
                 f"(band: PASTIS 25–75%)", x=0.01, ha="left", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def k_table(system, tag):
    """Mean (over resamples) of the total number of selected terms, summed over
    columns, per rule / target / estimator / dt."""
    P = dict(np.load(os.path.join(RES, "pastis", f"{prefix(tag, system)}_paths.npz")))
    dts = P["dts"]
    rows = []
    for k in [k for k in P if k.startswith("k_")]:
        head, meth, rule = k.split("__")              # k_<target>__<meth>__<rule>
        target = head[2:]
        kh = P[k]                                           # (R, L, ncol)
        if (kh < 0).any():
            continue
        for li, dt in enumerate(dts):
            rows.append(dict(rule=rule, target=target, method=meth, dt=dt,
                             k=kh[:, li].sum(1).mean()))
    if tag == "pastis":
        f = os.path.join(RES, "miosr", f"full_{system}_pool1_fits.npz")
        if os.path.exists(f):
            z = np.load(f)
            for k in [k for k in z.files if k.startswith("miosr__k_")]:
                target, meth = k[len("miosr__k_"):].split("__")
                for li, dt in enumerate(dts):
                    rows.append(dict(rule="CV", target=target, method=meth, dt=dt,
                                     k=z[k][:, li].sum(1).mean()))
    return pd.DataFrame(rows)


def plot_k(kt, system, path):
    from make_tables_pastis import truth
    targets = ["drift", "diff"]
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.6), constrained_layout=True, sharex=True)
    for i, target in enumerate(targets):
        ntrue = int((truth(system, target) != 0).sum())
        meths = [m for m in ORDER if m in set(kt[kt.target == target].method)]
        for j in range(4):
            ax = axs[i, j]
            if j >= len(meths):
                ax.axis("off")
                continue
            m = meths[j]
            for rule, color, ls in K_RULES:
                h = kt[(kt.target == target) & (kt.method == m) & (kt.rule == rule)].sort_values("dt")
                if len(h):
                    ax.plot(h.dt, h.k, color=color, ls=ls, lw=1.4, label=rule)
            ax.axhline(ntrue, color="#52514e", lw=0.8, ls=(0, (6, 2)))
            ax.set(xscale="log", title=f"{'drift' if target == 'drift' else 'diffusion'} "
                   f"{STYLE[m]['label']}")
            if j == 0:
                ax.set_ylabel("mean # selected terms\n(all columns)")
            if i == 1:
                ax.set_xlabel(r"$\Delta t$")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside right center", fontsize=8)
    fig.suptitle(f"{system}: chosen number of terms vs Δt for each rule "
                 f"(grey dashed: true number)", x=0.01, ha="left", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pastis")
    ap.add_argument("--systems", nargs="+", default=["double_well", "vdp", "lorenz"])
    a = ap.parse_args()
    out = os.path.join(HERE, "figures", "pastis")
    os.makedirs(out, exist_ok=True)
    for system in a.systems:
        if not os.path.exists(os.path.join(RES, "pastis", f"{prefix(a.tag, system)}_scores.csv")):
            print("skip", system)
            continue
        df = load_scores(system, a.tag)
        r = rates(df)
        r.to_csv(os.path.join(RES, "pastis", f"{prefix(a.tag, system)}_rates.csv"), index=False)
        pre = os.path.join(out, prefix(a.tag, system))
        for t in ("drift", "diff"):
            plot_selection(r, system, t, f"{pre}_selection_{t}.png")
        plot_coef_error(r, system, f"{pre}_coef_error.png")
        kt = k_table(system, a.tag)
        kt.to_csv(os.path.join(RES, "pastis", f"{prefix(a.tag, system)}_k_vs_dt.csv"), index=False)
        plot_k(kt, system, f"{pre}_k_vs_dt.png")
        print("wrote", pre + "_*.png")


if __name__ == "__main__":
    main()
