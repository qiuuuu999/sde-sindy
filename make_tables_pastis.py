"""'Which model was selected' tables, CV (Oct 13) and PASTIS (Oct 19), plus the
timing table.

  python make_tables_pastis.py [--tag pastis] [--systems double_well vdp lorenz]

For every system x target x estimator x column, at ~5 representative dt
(finest, ~1e-3, ~6e-3, ~2e-2, coarsest): % exact, % >= 1 extra, % >= 1 missing,
mean k, the 5 most frequent extra terms (frequency, mean coefficient when
selected) and the most frequent full model.

Inputs:  results/miosr/full_<system>_pool1_fits.npz   (Oct 13, k by CV; DW and VdP)
         results/pastis/<prefix>_paths.npz             (this run; every rule)
Outputs: results/pastis/<out>selected_models.csv / .md, <out>timing.csv / .md
"""
import argparse
import collections
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from systems import SYSTEMS, term_names  # noqa: E402
from truth import true_drift, true_diffusion  # noqa: E402

RES = os.path.join(HERE, "results")
METHODS = {"drift": ["FD1", "FD2", "Trap"], "diff": ["FD1", "FD2", "DS", "Trap"]}
MD_RULES = ["CV", "PASTIS", "PASTIS_rob"]
SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def pretty(name):
    """'x1^2*x2' -> 'x1²x2';  'sin(x1)^2' -> 'sin²(x1)'."""
    out = []
    for part in name.split("*"):
        if "^" in part:
            base, p = part.split("^")
            if base.startswith("sin("):
                out.append("sin" + p.translate(SUP) + base[3:])
            else:
                out.append(base + p.translate(SUP))
        else:
            out.append(part)
    return "·".join(out) if any(o.startswith("sin") for o in out) else "".join(out)


def names(system, target):
    cfg = SYSTEMS[system]
    if target == "drift":
        E = cfg.drift_E[cfg.drift_variants[cfg.primary]]
        return [pretty(n) for n in term_names(E)]
    return [pretty(n) for n in term_names(cfg.diff_E, sin=cfg.diff_sin)]


def col_names(system, target):
    cfg = SYSTEMS[system]
    if target == "drift":
        return [f"b{i + 1}" for i in range(cfg.d)]
    return [f"Σ{i + 1}{j + 1}" for (i, j) in cfg.pairs]


def truth(system, target):
    cfg = SYSTEMS[system]
    if target == "drift":
        return true_drift(system, cfg.drift_E[cfg.drift_variants[cfg.primary]])
    return true_diffusion(system, cfg.diff_E, cfg.pairs)


def rep_dts(dts):
    """Indices of the finest, ~1e-3, ~6e-3, ~2e-2 and coarsest dt (deduplicated)."""
    lg = np.log(dts)
    idx = [0] + [int(np.argmin(np.abs(lg - np.log(v)))) for v in (1e-3, 6e-3, 2e-2)] + [len(dts) - 1]
    return sorted(set(idx))


# ----------------------------------------------------------------------------
def load_cv(system):
    """{(target, meth): coef (R, L, p, ncol)} of the Oct 13 MIOSR + CV run."""
    f = os.path.join(RES, "miosr", f"full_{system}_pool1_fits.npz")
    if not os.path.exists(f):
        return None
    z = np.load(f)
    return {(t, m): z[f"miosr__{t}__{m}"] for t in METHODS for m in METHODS[t]}


def load_paths(prefix):
    f = os.path.join(RES, "pastis", f"{prefix}_paths.npz")
    return dict(np.load(f)) if os.path.exists(f) else None


def rule_coefs(P, target, meth, rule):
    """Coefficients (R, L, p, ncol) at k_hat of `rule`, from saved paths."""
    coef = P[f"path_coef__{target}__{meth}"]              # (R, L, ncol, Kp, p)
    kh = P[f"k_{target}__{meth}__{rule}"]                  # (R, L, ncol)
    if (kh < 0).any():
        return None
    R, L, ncol = kh.shape
    idx = kh[..., None, None]
    out = np.take_along_axis(coef, np.broadcast_to(idx, (R, L, ncol, 1, coef.shape[-1])), axis=3)
    return np.transpose(out[:, :, :, 0, :], (0, 1, 3, 2))


def column_summary(C, t, nm):
    """C: (R, p) coefficients of one column over resamples; t: true (p,)."""
    sel = C != 0
    ts = t != 0
    exact = np.all(sel == ts, axis=1)
    extra = np.any(sel & ~ts, axis=1)
    missing = np.any(~sel & ts, axis=1)
    freq = sel[:, ~ts].mean(0)
    cand = np.flatnonzero(~ts)
    order = np.argsort(-freq, kind="stable")
    top = []
    for o in order[:5]:
        if freq[o] == 0:
            break
        j = cand[o]
        top.append((nm[j], 100 * freq[o], float(C[sel[:, j], j].mean())))
    models = collections.Counter(tuple(np.flatnonzero(s)) for s in sel)
    mode, cnt = models.most_common(1)[0]
    return dict(exact=100 * exact.mean(), extra=100 * extra.mean(), missing=100 * missing.mean(),
                mean_k=sel.sum(1).mean(), true_k=int(ts.sum()),
                top_extra="; ".join(f"{n} {f:.0f}% ({c:+.2g})" for n, f, c in top),
                mode_model=" + ".join(nm[j] for j in mode) if mode else "(empty)",
                mode_pct=100 * cnt / len(sel),
                mode_is_true=bool(np.array_equal(np.isin(np.arange(len(t)), mode), ts)),
                true_model=" + ".join(nm[j] for j in np.flatnonzero(ts)) or "(empty)")


def tables(systems, tag):
    rows = []
    for system in systems:
        cfg = SYSTEMS[system]
        dts = cfg.dts
        prefix = system if tag == "pastis" else f"{tag}_{system}"
        P = load_paths(prefix)
        cv = load_cv(system) if tag == "pastis" else None
        rules = {}
        if cv is not None:
            rules["CV"] = cv
        if P is not None:
            crits = sorted({k.split("__")[-1] for k in P if k.startswith("k_")})
            for crit in crits:
                d = {}
                for t in METHODS:
                    for m in METHODS[t]:
                        c = rule_coefs(P, t, m, crit)
                        if c is not None:
                            d[(t, m)] = c
                if d:
                    rules[crit] = d
        for rule, d in rules.items():
            for (t, m), C in d.items():
                tr = truth(system, t)
                nm, cn = names(system, t), col_names(system, t)
                for li in rep_dts(dts):
                    for c in range(tr.shape[1]):
                        s = column_summary(C[:, li, :, c], tr[:, c], nm)
                        rows.append(dict(system=system, target=t, estimator=m, column=cn[c],
                                         dt=float(dts[li]), rule=rule, n=C.shape[0], **s))
    return pd.DataFrame(rows)


EST_LABEL = {"FD1": "FD1", "FD2": "FD2", "DS": "Drift-Sub", "Trap": "Trap"}


def to_markdown(df):
    out = ["# Which model was selected",
           "",
           "Per regression column, over the resamples (single trajectories). "
           "exact / extra / missing = % of resamples with exactly the true terms / "
           "≥ 1 extra term / ≥ 1 missing term. Extra terms: frequency over resamples "
           "and mean coefficient when selected. Most frequent model: its share of "
           "resamples (✓ = the true model).",
           "",
           "Rules: **CV** = Oct 13 MIOSR + blocked 5-fold CV + one-SE rule; **PASTIS** = "
           "MIOSR path + PASTIS (p = 0.001, n0 = whole library of the target); "
           "**PASTIS_rob** = same path, heteroscedasticity-robust information (our addition). "
           "Other rules are in the CSV.",
           ""]
    for system in df.system.unique():
        for t in ("drift", "diff"):
            for rule in MD_RULES:
                g = df[(df.system == system) & (df.target == t) & (df.rule == rule)]
                if g.empty:
                    continue
                out.append(f"## {system} — {'drift' if t == 'drift' else 'diffusion'} — {rule}")
                out.append("")
                out.append("| est. | col | Δt | exact | extra | missing | mean k (true) | "
                           "top extra terms | most frequent model |")
                out.append("|---|---|---|---|---|---|---|---|---|")
                for _, r in g.iterrows():
                    mode = f"{r.mode_model} ({r.mode_pct:.0f}%{' ✓' if r.mode_is_true else ''})"
                    out.append(f"| {EST_LABEL[r.estimator]} | {r.column} | {r["dt"]:g} | "
                               f"{r.exact:.0f} | {r.extra:.0f} | {r.missing:.0f} | "
                               f"{r.mean_k:.1f} ({r.true_k}) | {r.top_extra or '—'} | {mode} |")
                out.append("")
    return "\n".join(out)


# ----------------------------------------------------------------------------
def timing(systems, tag):
    """Solves and seconds per regression and per resample, CV vs PASTIS; plus the
    PASTIS-only cost implied by the early-stop bound, from the saved paths."""
    import pastis
    rows = []
    for system in systems:
        if tag == "pastis":
            f = os.path.join(RES, "miosr", f"full_{system}_pool1_timing.csv")
            if os.path.exists(f):
                t = pd.read_csv(f)
                rows.append(dict(system=system, rule="CV (Oct 13)", resamples=100,
                                 regressions=len(t), solves=int(t.solves.sum()),
                                 timeouts=int(t.timeouts.sum()), cpu_s=t.secs.sum()))
        prefix = system if tag == "pastis" else f"{tag}_{system}"
        f = os.path.join(RES, "pastis", f"{prefix}_timing.csv")
        P = load_paths(prefix)
        if not os.path.exists(f) or P is None:
            continue
        t = pd.read_csv(f)
        R = int(t["resample"].max()) + 1
        stop = str(P.get("stop", "full"))
        rows.append(dict(system=system, rule=f"path (stop={stop}), all rules", resamples=R,
                         regressions=len(t), solves=int(t.solves.sum()),
                         timeouts=int(t.timeouts.sum()), cpu_s=t.secs.sum()))
        # PASTIS alone: solves up to the early-stop bound of PASTIS(p = 0.001, n0)
        cfg = SYSTEMS[system]
        n_s, secs = 0, 0.0
        for key in [k for k in P if k.startswith("path_Q__")]:
            base = key[len("path_Q__"):]
            Q, s2, sec = P[key], P[f"path_s2__{base}"], P[f"path_secs__{base}"]
            ncol = Q.shape[2]
            n0 = (cfg.drift_E[cfg.drift_variants[cfg.primary]].shape[0] * cfg.d
                  if base.startswith("drift") else cfg.diff_E.shape[0] * len(cfg.pairs))
            c = np.log(n0 / pastis.P_DEFAULT)
            for idx in np.ndindex(Q.shape[:3]):
                q = Q[idx]
                q = q[~np.isnan(q)]
                best = -q[0] / (2 * s2[idx])
                for k in range(1, len(q)):
                    if -c * k < best:
                        break
                    n_s += 1
                    secs += sec[idx][k]
                    best = max(best, -q[k] / (2 * s2[idx]) - c * k)
        rows.append(dict(system=system, rule="PASTIS only (early stop)", resamples=R,
                         regressions=len(t), solves=n_s, timeouts=np.nan, cpu_s=secs))
    df = pd.DataFrame(rows)
    if len(df):
        df["solves_per_resample"] = df.solves / df.resamples
        df["cpu_s_per_resample"] = df.cpu_s / df.resamples
        df["ms_per_solve"] = 1000 * df.cpu_s / df.solves
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pastis")
    ap.add_argument("--systems", nargs="+", default=["double_well", "vdp", "lorenz"])
    a = ap.parse_args()
    out = os.path.join(RES, "pastis")
    os.makedirs(out, exist_ok=True)
    pre = "" if a.tag == "pastis" else f"{a.tag}_"
    df = tables(a.systems, a.tag)
    df.to_csv(os.path.join(out, f"{pre}selected_models.csv"), index=False)
    with open(os.path.join(out, f"{pre}selected_models.md"), "w") as f:
        f.write(to_markdown(df))
    tm = timing(a.systems, a.tag)
    tm.to_csv(os.path.join(out, f"{pre}timing.csv"), index=False)
    with open(os.path.join(out, f"{pre}timing.md"), "w") as f:
        f.write(tm.to_markdown(index=False, floatfmt=".3g") if len(tm) else "(no timing)")
    print(f"wrote {len(df)} table rows, {len(tm)} timing rows to {out}")


if __name__ == "__main__":
    main()
