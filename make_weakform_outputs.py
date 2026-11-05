"""Tables and figures of the Oct 24 weak-form run.  Reads only; never writes into results/pastis or figures/pastis.

  python make_weakform_outputs.py [--systems double_well vdp lorenz]

Inputs : results/weakform/<variant>/<system>/traj_XXXX_LYY.npz   (run_weakform.py)
         results/pastis/<system>_scores.csv, _paths.npz, _k_vs_dt.csv, results/miosr/full_*  (strong, Oct 13/19)
Outputs: results/weakform/<system>_scores.csv            one row per variant/rule/resample/estimator/dt
         results/weakform/<system>_rates.csv             % exact / extra / missing, coef error median + IQR
         results/weakform/selected_models_weak.{md,csv}  with fitted coefficients (mean ± sd) next to the truth
         results/weakform/selected_models_strong_coefs.{md,csv}   same for the Oct 13/19 strong fits
         results/weakform/timing_weak.{md,csv}
         figures/weakform/<system>_{exact,coef_error}.png, double_well_AB.png,
         figures/weakform/strong_k_vs_dt_<system>{,_appendix}.png  (readable version of the crowded figure)
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from systems import SYSTEMS  # noqa: E402
from make_tables_pastis import (names, col_names, truth, rep_dts, load_cv, load_paths,  # noqa: E402
                                rule_coefs)
from run_weakform import resample_trajs  # noqa: E402

RES = os.path.join(HERE, "results")
WRES = os.path.join(RES, "weakform")
FIG = os.path.join(HERE, "figures", "weakform")
RULES = ["PASTIS", "PASTIS_h", "PASTIS_w", "BIC"]
RULE_LABEL = {"PASTIS": "plain PASTIS", "PASTIS_h": "PASTIS_h (homosc.)", "PASTIS_w": "weighted PASTIS",
              "BIC": "BIC"}
METHODS = {"drift": ["WF1", "WF2", "WTr"], "diff": ["WF1", "WF2", "WDS", "WTr"]}
STRONG_OF = {"WF1": "FD1", "WF2": "FD2", "WTr": "Trap", "WDS": "DS"}
VARIANTS = {"double_well": ["main", "wide", "paperh"], "vdp": ["main"], "lorenz": ["main"]}
CAP = {"lorenz": 12}          # = weakform.KMAX_CAP (default 24)
# Lorenz weak form is a reduced run (Oct 25-26): 10 resamples, 6 dt levels, path capped at k = 12
REDUCED = {"lorenz": "reduced run: 10 resamples, 6 Δt levels, path capped at k = 12 (hit cap = not exact)"}


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_variant(system, variant):
    """Assemble the per-(trajectory, dt) files of one run.  Returns None if empty.
    coef[base]: (R, L, ncol, Kp, p) (nan where missing), k[(base, rule)]: (R, L, ncol)."""
    d = os.path.join(WRES, variant, system)
    files = glob.glob(os.path.join(d, "traj_*_L*.npz"))
    if not files:
        return None
    cfg = SYSTEMS[system]
    L = len(cfg.ms)
    perm = resample_trajs(100)
    have = {}
    for f in files:
        b = os.path.basename(f)
        have.setdefault(int(b[5:9]), []).append(int(b[11:13]))
    rs = [r for r, t in enumerate(perm) if t in have]
    out = dict(resamples=rs, trajs=[perm[r] for r in rs], coef={}, k={}, k_last={}, timing=[],
               levels=sorted({li for v in have.values() for li in v}))
    for ir, r in enumerate(rs):
        t = perm[r]
        for li in have[t]:
            z = np.load(os.path.join(d, f"traj_{t:04d}_L{li:02d}.npz"))
            for key in [k for k in z.files if k.startswith("coef__")]:
                base = key[len("coef__"):]
                C = z[key]                                       # (ncol, Kp, p)
                if base not in out["coef"]:
                    out["coef"][base] = np.full((len(rs), L, C.shape[0], 40, C.shape[2]), np.nan)
                    out["k_last"][base] = np.full((len(rs), L, C.shape[0]), -1)
                    for rule in RULES:
                        out["k"][(base, rule)] = np.full((len(rs), L, C.shape[0]), -1)
                out["coef"][base][ir, li, :, :C.shape[1]] = C
                out["k_last"][base][ir, li] = z[f"k_last__{base}"]
                for rule in RULES:
                    out["k"][(base, rule)][ir, li] = z[f"k__{base}__{rule}"]
            tm = dict(zip(z["timing_keys"], z["timing"]))
            st = z["stats"]
            out["timing"].append(dict(variant=variant, system=system, resample=r, traj=t, level=li,
                                      dt=float(cfg.dts[li]), solves=st[:, 0].sum(),
                                      timeouts=st[:, 1].sum(), fit_secs=st[:, 2].sum(),
                                      cov_rows=float(z["rows__cov_rows"]) if "rows__cov_rows" in z.files else np.nan,
                                      **{k: float(v) for k, v in tm.items()}))
    return out


def rule_fits(V, base, rule):
    """(R, L, p, ncol) coefficients at k_hat of `rule` (nan where missing / unavailable)."""
    C = V["coef"][base]
    kh = V["k"][(base, rule)]
    R, L, ncol, Kp, p = C.shape
    out = np.full((R, L, p, ncol), np.nan)
    for r in range(R):
        for li in range(L):
            for c in range(ncol):
                k = kh[r, li, c]
                if k >= 0:
                    out[r, li, :, c] = C[r, li, c, k]
    return out


# ---------------------------------------------------------------------------
# scores
# ---------------------------------------------------------------------------
def scores(system, variant, V):
    cfg = SYSTEMS[system]
    rows = []
    for base in V["coef"]:
        target, meth = base.split("__")
        T = truth(system, target)
        ts = T != 0
        for rule in RULES:
            F = rule_fits(V, base, rule)
            kh, kl = V["k"][(base, rule)], V["k_last"][base]
            for ir, r in enumerate(V["resamples"]):
                for li in V["levels"]:
                    e = F[ir, li]
                    if np.isnan(e).any():
                        continue
                    es = e != 0
                    extra, missing = int(np.sum(es & ~ts)), int(np.sum(~es & ts))
                    cens = rule in ("PASTIS", "BIC") and bool(np.any(kh[ir, li] == kl[ir, li]))
                    # Oct 26: the path is never extended past the cap; k_hat at the cap = "hit cap"
                    # (always more terms than the truth, so it is scored as not exact)
                    hit = rule in ("PASTIS_h", "PASTIS_w") and bool(np.any((kh[ir, li] == kl[ir, li])
                                                                         & (kl[ir, li] >= CAP.get(system, 24))))
                    rows.append(dict(variant=variant, rule=rule, resample=r, target=target, method=meth,
                                     strong=STRONG_OF[meth], dt=float(cfg.dts[li]), n_extra=extra,
                                     n_missing=missing, exact=(extra == 0 and missing == 0),
                                     rel_coef_err=np.linalg.norm(e - T) / np.linalg.norm(T),
                                     k_total=int(es.sum()), censored=cens, hit_cap=hit))
    return pd.DataFrame(rows)


def rates(df, keys):
    g = df.groupby(keys)
    out = g.agg(n=("exact", "size"), exact=("exact", "mean"),
                extra=("n_extra", lambda x: np.mean(x > 0)), missing=("n_missing", lambda x: np.mean(x > 0)),
                err_med=("rel_coef_err", "median"),
                err_q25=("rel_coef_err", lambda x: np.quantile(x, 0.25)),
                err_q75=("rel_coef_err", lambda x: np.quantile(x, 0.75)),
                k_mean=("k_total", "mean")).reset_index()
    if "censored" in df:
        out = out.merge(g.censored.mean().rename("censored").reset_index(), on=keys)
    if "hit_cap" in df:
        out = out.merge(g.hit_cap.mean().rename("hit_cap").reset_index(), on=keys)
    for c in ("exact", "extra", "missing", "censored", "hit_cap"):
        if c in out:
            out[c] *= 100
    return out


def strong_scores(system):
    f = os.path.join(RES, "pastis", f"{system}_scores.csv")
    if not os.path.exists(f):
        return None
    df = pd.read_csv(f)
    df = df[df.criterion.isin(["PASTIS", "PASTIS_rob", "BIC"])].copy()
    df["k_total"] = np.nan
    return df.rename(columns={"criterion": "rule"})


# ---------------------------------------------------------------------------
# selected-model tables with coefficient values
# ---------------------------------------------------------------------------
def fmt_ms(x):
    if len(x) == 0:
        return "—"
    if len(x) == 1:
        return f"{float(x[0]):+.4g} (1 fit)"
    return f"{float(np.mean(x)):+.4g} ± {float(np.std(x, ddof=1)):.2g}"


def column_coef_summary(C, t, nm, ntop=3):
    """C: (R, p) coefficients of one column over resamples (rows with nan dropped)."""
    C = C[~np.isnan(C).any(1)]
    sel = C != 0
    ts = t != 0
    out = dict(n=len(C), exact=100 * np.all(sel == ts, 1).mean(), extra=100 * np.any(sel & ~ts, 1).mean(),
               missing=100 * np.any(~sel & ts, 1).mean(), mean_k=sel.sum(1).mean(), true_k=int(ts.sum()))
    tt = []
    for j in np.flatnonzero(ts):
        tt.append(f"{nm[j]}: {t[j]:+.4g} → {fmt_ms(C[sel[:, j], j])}"
                  + (f" ({100 * sel[:, j].mean():.0f}%)" if sel[:, j].mean() < 1 else ""))
    out["true_terms"] = "; ".join(tt) if tt else "(none)"
    freq = sel.mean(0) * ~ts
    top = [j for j in np.argsort(-freq, kind="stable")[:ntop] if freq[j] > 0]
    out["top_extra"] = "; ".join(f"{nm[j]} {100 * freq[j]:.0f}% ({fmt_ms(C[sel[:, j], j])})" for j in top) or "—"
    return out


def coef_table_rows(system, label_form, fits_by_rule_meth, dts_idx, target_methods):
    """fits_by_rule_meth[(rule, target, meth)] = (R, L, p, ncol)."""
    cfg = SYSTEMS[system]
    rows = []
    for (rule, target, meth), F in fits_by_rule_meth.items():
        T = truth(system, target)
        nm = names(system, target)
        cn = col_names(system, target)
        for li in dts_idx:
            if np.isnan(F[:, li]).all():
                continue
            for c in range(T.shape[1]):
                s = column_coef_summary(F[:, li, :, c], T[:, c], nm)
                rows.append(dict(system=system, form=label_form, rule=rule, target=target, method=meth,
                                 col=cn[c], dt=float(cfg.dts[li]), **s))
    return rows


def write_coef_md(df, path, title, intro):
    lines = [f"# {title}", "", intro, ""]
    for (system, form, target, rule), g in df.groupby(["system", "form", "target", "rule"], sort=False):
        lines += [f"## {system} — {target} — {form} — {RULE_LABEL.get(rule, rule)}", "",
                  "| est. | col | Δt | exact | extra | missing | mean k (true) | true terms: true → fitted mean ± sd | top extra terms: freq (mean ± sd) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in g.itertuples():
            lines.append(f"| {r.method} | {r.col} | {r.dt:g} | {r.exact:.0f} | {r.extra:.0f} | {r.missing:.0f} | "
                         f"{r.mean_k:.1f} ({r.true_k}) | {r.true_terms} | {r.top_extra} |")
        lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


ORDER_RULES = {"PASTIS": 0, "PASTIS_h": 1, "PASTIS_w": 2, "BIC": 3, "CV": -1, "PASTIS_rob": 2}


def weak_coef_tables(systems, loaded):
    rows = []
    for system in systems:
        V = loaded.get((system, "main"))
        if V is None:
            continue
        cfg = SYSTEMS[system]
        idx = [i for i in rep_dts(cfg.dts) if i in V["levels"]]
        if not idx:
            idx = V["levels"][:1]
        fits = {}
        for target in ("drift", "diff"):
            for rule in ("PASTIS", "PASTIS_h", "PASTIS_w"):
                for meth in METHODS[target]:
                    base = f"{target}__{meth}"
                    if base in V["coef"]:
                        fits[(rule, target, meth)] = rule_fits(V, base, rule)
        rows += coef_table_rows(system, "weak (main grid)", fits, idx, METHODS)
        if system == "double_well":
            for var in ("wide", "paperh"):
                Vv = loaded.get((system, var))
                if Vv is None:
                    continue
                fits = {(rule, "diff", m): rule_fits(Vv, f"diff__{m}", rule)
                        for rule in ("PASTIS", "PASTIS_h", "PASTIS_w") for m in METHODS["diff"]
                        if f"diff__{m}" in Vv["coef"]}
                rows += coef_table_rows(system, f"weak ({var} grid)", fits,
                                        [i for i in rep_dts(cfg.dts) if i in Vv["levels"]], METHODS)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(WRES, "selected_models_weak.csv"), index=False)
    write_coef_md(df, os.path.join(WRES, "selected_models_weak.md"), "Weak form: which model was selected, with fitted coefficients",
                  "Per regression column, over the resamples (single trajectories, the same 100 as Oct 19; Lorenz: 10 of them, 6 Δt levels, path capped at k = 12). "
                  "exact / extra / missing = % of resamples with exactly the true terms / ≥ 1 extra / ≥ 1 missing. "
                  "True terms: true value → mean ± sd of the fitted coefficient over the resamples that selected it "
                  "(selection % in brackets if < 100). Rules: plain PASTIS (rows equally noisy), PASTIS_h (noise constant "
                  "per data point: the analogue of strong plain PASTIS), weighted PASTIS (row covariance from the weak pilot). "
                  "Plain PASTIS on VdP / Lorenz is censored at the end of the computed path (it always over-selects there).")
    return df


def strong_coef_tables(systems):
    rows = []
    SM = {"drift": ["FD1", "FD2", "Trap"], "diff": ["FD1", "FD2", "DS", "Trap"]}
    for system in systems:
        cfg = SYSTEMS[system]
        P = load_paths(system)
        cv = load_cv(system)
        idx = rep_dts(cfg.dts)
        fits = {}
        for target in ("drift", "diff"):
            for rule in ("CV", "PASTIS", "PASTIS_rob"):
                for meth in SM[target]:
                    if rule == "CV":
                        if cv is None:
                            continue
                        F = cv[(target, meth)]
                    else:
                        if P is None:
                            continue
                        F = rule_coefs(P, target, meth, rule)
                        if F is None:
                            continue
                    fits[(rule, target, meth)] = F.astype(float)
        rows += coef_table_rows(system, "strong", fits, idx, SM)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(WRES, "selected_models_strong_coefs.csv"), index=False)
    write_coef_md(df, os.path.join(WRES, "selected_models_strong_coefs.md"),
                  "Strong form (Oct 13 CV, Oct 19 PASTIS): which model was selected, with fitted coefficients",
                  "Same content as results/pastis/selected_models.md, plus the fitted coefficient values: "
                  "true value → mean ± sd over the resamples that selected the term (selection % if < 100). "
                  "Rules: CV (Oct 13, DW and VdP only), plain PASTIS, robust PASTIS. Read from results/pastis/<system>_paths.npz "
                  "and results/miosr/full_<system>_pool1_fits.npz; nothing was refitted.")
    return df


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9})
    return plt


STY = {  # (form, rule) -> color, marker, linestyle, label
    ("strong", "PASTIS"): ("#1f77b4", "o", "--", "strong: plain PASTIS"),
    ("strong", "PASTIS_rob"): ("#ff7f0e", "s", "--", "strong: robust PASTIS"),
    ("weak", "PASTIS"): ("#7f7f7f", "^", "-", "weak: plain PASTIS"),
    ("weak", "PASTIS_h"): ("#2ca02c", "D", "-", "weak: PASTIS_h (no weighting)"),
    ("weak", "PASTIS_w"): ("#d62728", "v", "-", "weak: weighted PASTIS"),
}


def fig_compare(system, wr, sr, path, value, ylabel, logy=False, variant="main"):
    plt = _plt()
    targets = ["drift", "diff"]
    fig, axs = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True, constrained_layout=True)
    for i, target in enumerate(targets):
        for j, meth in enumerate(METHODS[target] + ([None] if target == "drift" else [])):
            ax = axs[i, j]
            if meth is None:
                ax.axis("off")
                continue
            for (form, rule), (col, mk, ls, lab) in STY.items():
                if form == "strong":
                    if sr is None:
                        continue
                    h = sr[(sr.target == target) & (sr.method == STRONG_OF[meth]) & (sr.rule == rule)]
                else:
                    h = wr[(wr.variant == variant) & (wr.target == target) & (wr.method == meth) & (wr.rule == rule)]
                h = h.sort_values("dt")
                if len(h):
                    ax.plot(h.dt, h[value], color=col, marker=mk, ms=4, ls=ls, lw=1.3, label=lab)
            ax.set(xscale="log", title=f"{'drift' if target == 'drift' else 'diffusion'}: {meth} (weak) / {STRONG_OF[meth]} (strong)")
            if logy:
                ax.set_yscale("log")
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 1:
                ax.set_xlabel("Δt")
            ax.grid(alpha=0.3, which="both")
    h, l = axs[0, 0].get_legend_handles_labels()
    axs[0, 3].legend(h, l, loc="center", fontsize=9, frameon=False)
    fig.suptitle(f"{system}: strong (dashed) vs weak form (solid), {ylabel}, "
                 + (f"same 10 resamples for both forms; weak = {REDUCED[system]}" if system in REDUCED
                    else "100 single-trajectory resamples"), x=0.01, ha="left", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_AB(wr, sr, path):
    """DW diffusion % exact: strong plain / robust vs weak main and wide grids, no-weighting rule PASTIS_h."""
    plt = _plt()
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True, constrained_layout=True)
    lines = [("strong", None, "PASTIS", "#1f77b4", "o", "--", "strong: plain PASTIS"),
             ("strong", None, "PASTIS_rob", "#ff7f0e", "s", "--", "strong: robust PASTIS"),
             ("weak", "main", "PASTIS_h", "#2ca02c", "D", "-", "weak, grid 1–99%: no weighting (PASTIS_h)"),
             ("weak", "wide", "PASTIS_h", "#9467bd", "P", "-", "weak, grid 0.05–99.95%: no weighting (PASTIS_h)"),
             ("weak", "wide", "PASTIS_w", "#d62728", "v", "-", "weak, grid 0.05–99.95%: weighted PASTIS")]
    for ax, meth in zip(axs, METHODS["diff"]):
        for form, var, rule, col, mk, ls, lab in lines:
            if form == "strong":
                if sr is None:
                    continue
                h = sr[(sr.target == "diff") & (sr.method == STRONG_OF[meth]) & (sr.rule == rule)]
            else:
                h = wr[(wr.variant == var) & (wr.target == "diff") & (wr.method == meth) & (wr.rule == rule)]
            h = h.sort_values("dt")
            if len(h):
                ax.plot(h.dt, h.exact, color=col, marker=mk, ms=4, ls=ls, lw=1.3, label=lab)
        ax.set(xscale="log", title=f"diffusion {meth} / {STRONG_OF[meth]}", xlabel="Δt")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("% exact model (100 resamples)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle("Double well, diffusion: does the weak form select the true model without noise weighting?",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


MAIN_K = [("PASTIS", "#1f77b4", "o", "-", "plain PASTIS"), ("PASTIS_rob", "#ff7f0e", "s", "-", "robust PASTIS"),
          ("CV", "#2ca02c", "^", "-", "CV (Oct 13)")]
APP_K = [("PASTIS_p01", "#1f77b4", "o", "PASTIS p = 0.01"), ("PASTIS_col", "#17becf", "s", "PASTIS per-column n0"),
         ("AIC", "#d62728", "^", "AIC"), ("BIC", "#9467bd", "v", "BIC"),
         ("DG_ratio", "#8c564b", "P", "thesis ratio rule"), ("DG_jump", "#e377c2", "X", "thesis jump rule"),
         ("DG_AIC", "#7f7f7f", "D", "thesis AIC"), ("DG_BIC", "#bcbd22", "*", "thesis BIC")]


def fig_k_readable(system):
    """Readable version of figures/pastis/<system>_k_vs_dt.png (Phase 4)."""
    f = os.path.join(RES, "pastis", f"{system}_k_vs_dt.csv")
    if not os.path.exists(f):
        return
    kt = pd.read_csv(f)
    plt = _plt()
    SM = {"drift": ["FD1", "FD2", "Trap"], "diff": ["FD1", "FD2", "DS", "Trap"]}
    for which, rules in (("main", MAIN_K), ("appendix", APP_K)):
        fig, axs = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True, constrained_layout=True)
        for i, target in enumerate(("drift", "diff")):
            ntrue = int((truth(system, target) != 0).sum())
            for j in range(4):
                ax = axs[i, j]
                if j >= len(SM[target]):
                    ax.axis("off")
                    continue
                m = SM[target][j]
                for spec in rules:
                    rule, col, mk = spec[0], spec[1], spec[2]
                    lab = spec[-1]
                    h = kt[(kt.target == target) & (kt.method == m) & (kt.rule == rule)].sort_values("dt")
                    if len(h):
                        ax.plot(h.dt, h.k, color=col, marker=mk, ms=4.5, lw=1.5, label=lab)
                ax.axhline(ntrue, color="black", lw=1.4, ls="--", label=f"true number ({ntrue})")
                ax.set(xscale="log", title=f"{'drift' if target == 'drift' else 'diffusion'} {m}")
                if which == "appendix":
                    ax.set_yscale("symlog", linthresh=10)
                if j == 0:
                    ax.set_ylabel("mean # selected terms (all columns)")
                if i == 1:
                    ax.set_xlabel("Δt")
                ax.grid(alpha=0.3)
        h, l = axs[0, 0].get_legend_handles_labels()
        axs[0, 3].legend(h, l, loc="center", fontsize=9, frameon=False)
        ttl = ("chosen number of terms vs Δt: plain PASTIS, robust PASTIS, CV"
               if which == "main" else "appendix: the other rules (log scale above 10)")
        fig.suptitle(f"{system} (strong form, Oct 19): {ttl}", x=0.01, ha="left", fontsize=11)
        fig.savefig(os.path.join(FIG, f"strong_k_vs_dt_{system}" + ("" if which == "main" else "_appendix") + ".png"),
                    dpi=130)
        plt.close(fig)


# ---------------------------------------------------------------------------
# timing
# ---------------------------------------------------------------------------
def strong_timing(system):
    """Strong per-trajectory cost: sums stage (simulation + sums + stage-1 drift MIOSR, from the
    Oct 19 log) and the PASTIS fits (from results/pastis/<system>_timing.csv)."""
    import re
    secs = []
    with open(os.path.join(RES, "pastis_run.log")) as f:
        for line in f:
            m = re.search(rf"\] {system}: traj \d+ ([\d.]+)s \(drift MIOSR", line)
            if m:
                secs.append(float(m.group(1)))
    t = pd.read_csv(os.path.join(RES, "pastis", f"{system}_timing.csv"))
    fit = t.groupby("resample").secs.sum()
    return dict(system=system, form="strong", sums_or_rows_s=np.median(secs) if secs else np.nan,
                fit_s=fit.median(), solves=t.groupby("resample").solves.sum().median())


def timing(loaded):
    rows = []
    for (system, variant), V in loaded.items():
        if V is None or variant != "main":
            continue
        t = pd.DataFrame(V["timing"])
        per = t.groupby("resample").agg(level_total=("level_total", "sum"), rows1=("rows1", "sum"),
                                        cov_s=("cov", "sum"),
                                        rows2=("rows2", "sum"), fit_drift=("fit_drift", "sum"),
                                        fit_diff=("fit_diff", "sum"), solves=("solves", "sum"),
                                        timeouts=("timeouts", "sum"), sim=("simulate_all_levels", "first"),
                                        nlev=("level", "size"))
        rows.append(dict(system=system, form="weak", n_resamples=len(per), levels=int(per.nlev.median()),
                         sums_or_rows_s=float((per.rows1 + per.cov_s + per.rows2 + per.sim).median()),
                         of_which_cov_s=float(per.cov_s.median()),
                         fit_s=float((per.fit_drift + per.fit_diff).median()),
                         total_s=float(per.level_total.median() + per.sim.median()),
                         solves=float(per.solves.median()), timeouts=int(per.timeouts.sum())))
        try:
            s = strong_timing(system)
            s.update(n_resamples=100, levels=len(SYSTEMS[system].ms),
                     total_s=s["sums_or_rows_s"] + s["fit_s"], timeouts=np.nan)
            rows.append(s)
        except Exception as e:  # noqa: BLE001
            print("strong timing unavailable:", e)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(WRES, "timing_weak.csv"), index=False)
    lines = ["# Timing: weak vs strong form (CPU seconds per single-trajectory resample, median; 10 workers in parallel)", "",
             "weak: rows + covariance Grams + simulation (\"rows\") and MIOSR paths with all four rules (\"fit\"). "
             "strong (Oct 19): the sums stage (simulation, sums, stage-1 drift MIOSR; per-trajectory time from the log) "
             "and the PASTIS fits with every rule (full path k = 0..12; Lorenz: early stop).", "",
             "| system | form | resamples | Δt levels | rows / sums (s) | fits (s) | total (s) | MIOSR solves | timeouts |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        lines.append(f"| {r.system} | {r.form} | {r.n_resamples} | {r.levels} | {r.sums_or_rows_s:.0f} | {r.fit_s:.0f} | "
                     f"{r.total_s:.0f} | {r.solves:.0f} | {'' if pd.isna(r.timeouts) else int(r.timeouts)} |")
    with open(os.path.join(WRES, "timing_weak.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return df


# ---------------------------------------------------------------------------
# key numbers for the report
# ---------------------------------------------------------------------------
def key_numbers(systems, loaded):
    L = ["# Key numbers (weak form, Oct 24 run; Lorenz reduced run Oct 25-26)", ""]
    # 1. % exact averaged over fine dt, strong vs weak
    L += ["## % exact, averaged over Δt ≤ 0.01 (100 resamples each; Lorenz: the 10 resamples and 4 Δt ≤ 0.01 of the reduced run, strong form on the same ones)", "",
          "| system | target | estimator weak / strong | strong plain | strong robust | weak plain | weak PASTIS_h | weak weighted | weak BIC |",
          "|---|---|---|---|---|---|---|---|---|"]
    for system in systems:
        p, ps = os.path.join(WRES, f"{system}_rates.csv"), os.path.join(WRES, f"{system}_strong_rates.csv")
        if not os.path.exists(p):
            continue
        w = pd.read_csv(p)
        w = w[(w.variant == "main") & (w.dt <= 0.01 + 1e-12)]
        sr = pd.read_csv(ps) if os.path.exists(ps) else None
        if sr is not None:
            sr = sr[sr.dt <= 0.01 + 1e-12]
        for target in ("drift", "diff"):
            for m in METHODS[target]:
                def avg(df, meth, rule):
                    if df is None:
                        return np.nan
                    q = df[(df.target == target) & (df.method == meth) & (df.rule == rule)]
                    return q.exact.mean() if len(q) else np.nan
                vals = [avg(sr, STRONG_OF[m], "PASTIS"), avg(sr, STRONG_OF[m], "PASTIS_rob")] + \
                       [avg(w, m, r) for r in RULES]
                L.append(f"| {system} | {target} | {m} / {STRONG_OF[m]} | " +
                         " | ".join("–" if np.isnan(v) else f"{v:.0f}" for v in vals) + " |")
    L.append("")
    # 2. DW diffusion, variants
    p = os.path.join(WRES, "double_well_rates.csv")
    if os.path.exists(p):
        w = pd.read_csv(p)
        w = w[(w.target == "diff") & (w.dt <= 0.01 + 1e-12)]
        L += ["## Double-well diffusion: % exact averaged over Δt ≤ 0.01, by grid", "",
              "| grid | estimator | plain | PASTIS_h | weighted | BIC | median coef err (PASTIS_h) |", "|---|---|---|---|---|---|---|"]
        for var in ("main", "wide", "paperh"):
            for m in METHODS["diff"]:
                q = w[(w.variant == var) & (w.method == m)]
                if not len(q):
                    continue
                vals = [q[q.rule == r].exact.mean() for r in RULES]
                e = q[q.rule == "PASTIS_h"].err_med.median()
                L.append(f"| {var} | {m} | " + " | ".join("–" if np.isnan(v) else f"{v:.0f}" for v in vals)
                         + f" | {e:.2%} |")
        L.append("")
    # 3. coefficient error, strong vs weak, fine and coarse dt
    L += ["## Median relative coefficient error at the finest Δt and at Δt ≈ 0.02 (weak weighted vs strong robust; weak PASTIS_h vs strong plain)", "",
          "| system | target | weak / strong | Δt | strong plain | weak PASTIS_h | strong robust | weak weighted |", "|---|---|---|---|---|---|---|---|"]
    for system in systems:
        p, ps = os.path.join(WRES, f"{system}_rates.csv"), os.path.join(WRES, f"{system}_strong_rates.csv")
        if not (os.path.exists(p) and os.path.exists(ps)):
            continue
        w = pd.read_csv(p)
        w = w[w.variant == "main"]
        sr = pd.read_csv(ps)
        dts = np.sort(w.dt.unique())
        for dt in (dts[0], dts[np.argmin(np.abs(np.log(dts / 0.02)))]):
            for target in ("drift", "diff"):
                for m in METHODS[target]:
                    def e(df, meth, rule):
                        q = df[(df.target == target) & (df.method == meth) & (df.rule == rule) & np.isclose(df.dt, dt)]
                        return q.err_med.iloc[0] if len(q) else np.nan
                    v = [e(sr, STRONG_OF[m], "PASTIS"), e(w, m, "PASTIS_h"), e(sr, STRONG_OF[m], "PASTIS_rob"), e(w, m, "PASTIS_w")]
                    L.append(f"| {system} | {target} | {m} / {STRONG_OF[m]} | {dt:g} | " +
                             " | ".join("–" if np.isnan(x) else f"{x:.2%}" for x in v) + " |")
    L.append("")
    # 4. fixed vs random extra terms, WF1 vs the others, against the FD1 bias prediction
    L += ["## Extra terms: fixed (bias) or random? Terms selected in ≥ 50% of resamples by weighted PASTIS", "",
          "fixed = selected in ≥ 80% with |mean| ≥ 3 sd. pred = first-order FD1 bias prediction from results/pastis/<system>_fd1_bias.csv (same term, same Δt) where available.", "",
          "| system | Δt | target | col | weak estimator | term | freq | mean ± sd | fixed? | FD1 pred (1st order) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for system in systems:
        V = loaded.get((system, "main"))
        if V is None:
            continue
        cfg = SYSTEMS[system]
        fb = os.path.join(RES, "pastis", f"{system}_fd1_bias.csv")
        fb = pd.read_csv(fb) if os.path.exists(fb) else None
        dts = cfg.dts
        for dt0 in (0.006, 0.02):
            li = int(np.argmin(np.abs(dts - dt0)))
            if li not in V["levels"]:
                continue
            for target in ("drift", "diff"):
                T, nm, cn = truth(system, target), names(system, target), col_names(system, target)
                for m in METHODS[target]:
                    F = rule_fits(V, f"{target}__{m}", "PASTIS_w")[:, li]       # (R, p, ncol)
                    F = F[~np.isnan(F).any((1, 2))]
                    for c in range(T.shape[1]):
                        sel = F[:, :, c] != 0
                        for j in np.flatnonzero((sel.mean(0) >= 0.5) & (T[:, c] == 0)):
                            x = F[sel[:, j], j, c]
                            fixed = sel[:, j].mean() >= 0.8 and abs(x.mean()) >= 3 * x.std(ddof=1)
                            pred = ""
                            if fb is not None:
                                q = fb[(fb.target == target) & (fb.column == cn[c]) & (fb.term == nm[j]) & np.isclose(fb.dt, dts[li])]
                                if len(q):
                                    pred = f"{q.pred1.iloc[0]:+.3g}"
                            L.append(f"| {system} | {dts[li]:g} | {target} | {cn[c]} | {m} | {nm[j]} | {100 * sel[:, j].mean():.0f}% | "
                                     f"{x.mean():+.3g} ± {x.std(ddof=1):.1g} | {'yes' if fixed else 'no'} | {pred} |")
    L.append("")
    with open(os.path.join(WRES, "key_numbers.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=["double_well", "vdp", "lorenz"])
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    loaded = {}
    allr = []
    for system in a.systems:
        dfs = []
        for var in VARIANTS[system]:
            V = load_variant(system, var)
            if V is None:
                continue
            loaded[(system, var)] = V
            dfs.append(scores(system, var, V))
            print(f"{system}/{var}: {len(V['resamples'])} resamples, levels {V['levels']}", flush=True)
        fig_k_readable(system)
        if not dfs:
            continue
        df = pd.concat(dfs)
        df.to_csv(os.path.join(WRES, f"{system}_scores.csv"), index=False)
        wr = rates(df, ["variant", "rule", "target", "method", "dt"])
        wr.to_csv(os.path.join(WRES, f"{system}_rates.csv"), index=False)
        sdf = strong_scores(system)
        Vm = loaded.get((system, "main"))
        if sdf is not None and Vm is not None and system in REDUCED:
            # compare on identical data: the resamples and dt levels of the reduced weak run
            lv = np.asarray(SYSTEMS[system].dts)[Vm["levels"]]
            sdf = sdf[sdf["resample"].isin(Vm["resamples"]) & np.isclose(sdf.dt.values[:, None], lv[None]).any(1)]
        sr = None if sdf is None else rates(sdf, ["rule", "target", "method", "dt"])
        if sr is not None:
            sr.to_csv(os.path.join(WRES, f"{system}_strong_rates.csv"), index=False)
        fig_compare(system, wr, sr, os.path.join(FIG, f"{system}_exact.png"), "exact", "% exact model")
        fig_compare(system, wr, sr, os.path.join(FIG, f"{system}_coef_error.png"), "err_med",
                    "median relative coefficient error", logy=True)
        if system == "double_well":
            fig_AB(wr, sr, os.path.join(FIG, "double_well_AB.png"))
            for var in ("wide", "paperh"):
                if (system, var) in loaded:
                    fig_compare(system, wr, sr, os.path.join(FIG, f"{system}_exact_{var}.png"), "exact",
                                "% exact model", variant=var)
        allr.append(wr.assign(system=system))
    weak_coef_tables(a.systems, loaded)
    strong_coef_tables([s for s in a.systems])
    timing(loaded)
    key_numbers(a.systems, loaded)


if __name__ == "__main__":
    main()
