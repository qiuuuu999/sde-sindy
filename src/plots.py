"""Figures in the layout of the paper's Figs 7.1-7.6:
(left) Err_m vs dt, log-log, with linear and quadratic guide lines;
(center) Err_var vs dt at full T; (right) Err_var vs T at a fixed dt."""
import numpy as np
import matplotlib.pyplot as plt

# fixed method -> color/marker (color follows the method in every figure)
STYLE = {
    "FD1": dict(color="#2a78d6", marker="o", label="FD-Ord 1"),
    "FD2": dict(color="#eb6834", marker="s", label="FD-Ord 2"),
    "DS": dict(color="#eda100", marker="^", label="Drift-Sub"),
    "Trap": dict(color="#1baf7a", marker="D", label="Trapezoidal"),
}
ORDER = ["FD1", "FD2", "DS", "Trap"]

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b",
    "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9.5, "axes.titlesize": 10.5, "legend.fontsize": 8.5,
    "legend.frameon": False, "lines.linewidth": 1.8, "lines.markersize": 4.5,
})


def _guides(ax, dts, anchor_dt, anchor_err):
    x = np.array([dts.min(), dts.max()])
    for p, ls, lab in [(1, (0, (4, 3)), "Linear"), (2, (0, (1.5, 2)), "Quadratic")]:
        ax.plot(x, anchor_err * (x / anchor_dt) ** p, color="#52514e", ls=ls, lw=1.1, label=lab)


def figure_system(err_df, T_df, system, target, variant, title, savepath=None):
    g = err_df[(err_df.system == system) & (err_df.target == target) & (err_df.variant == variant)]
    meths = [m for m in ORDER if m in set(g.method)]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True)
    ax = axs[0]
    for m in meths:
        h = g[g.method == m].sort_values("dt")
        ax.plot(h.dt, h.Err_m, **STYLE[m])
    floor = g.groupby("dt").noise_floor.median().sort_index()
    ax.plot(floor.index, floor.values, color="#a3a29d", lw=1.0, ls="-",
            label=r"MC noise floor $\sqrt{Err_{var}/n}$")
    h1 = g[g.method == "FD1"].sort_values("dt")
    mid = len(h1) // 2
    _guides(ax, h1.dt.values, h1.dt.values[-1], h1.Err_m.values[-1])
    ax.set(xscale="log", yscale="log", xlabel=r"$\Delta t$", ylabel=r"$Err_m$",
           title=f"{target.capitalize()} mean error")
    lo = max(min(g.Err_m[g.Err_m > 0].min(), floor.min()) / 2, 1e-6)
    ax.set_ylim(lo, max(g.Err_m.max() * 2, 1e-3))
    handles, labels = ax.get_legend_handles_labels()
    ax = axs[1]
    for m in meths:
        h = g[g.method == m].sort_values("dt")
        ax.plot(h.dt, h.Err_var, **STYLE[m])
    ax.set(xscale="log", yscale="log", xlabel=r"$\Delta t$", ylabel=r"$Err_{var}$",
           title=f"{target.capitalize()} variance (full T)")
    ax = axs[2]
    if T_df is not None and len(T_df):
        t = T_df[(T_df.system == system) & (T_df.target == target) & (T_df.variant == variant)]
        for m in meths:
            h = t[t.method == m].sort_values("T")
            ax.plot(h["T"], h.Err_var, **STYLE[m])
        if len(t):
            Ts = np.sort(t["T"].unique())
            ref = t[t.method == "FD1"].sort_values("T").Err_var.values
            ax.plot(Ts, ref[-1] * Ts[-1] / Ts, color="#52514e", ls=(0, (4, 3)), lw=1.1, label="1/T")
            ax.set_title(f"{target.capitalize()} variance vs T ($\\Delta t$={t.dt.iloc[0]:g})")
    ax.set(xscale="log", yscale="log", xlabel="T", ylabel=r"$Err_{var}$")
    fig.suptitle(title, fontsize=11.5, x=0.01, ha="left")
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels))
    if savepath:
        fig.savefig(savepath, dpi=130)
    return fig
