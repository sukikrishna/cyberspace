#!/usr/bin/env python3
"""Turn PopWatch raw runs into tables, figures, and a findings brief.

Reads research/outputs/popwatch/raw/*.pkl and writes
    research/outputs/popwatch/tables/*.csv|json
    research/outputs/popwatch/figures/*.png
    research/outputs/popwatch/FINDINGS_popwatch.md
"""

from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from popwatch import detectors as D  # noqa: E402
from popwatch.scaling import binom_ci, compare_forms, fit_power_law  # noqa: E402

OUT = ROOT / "outputs" / "popwatch"
RAW, FIG, TAB = OUT / "raw", OUT / "figures", OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# Validated categorical palette (fixed order, never cycled) + neutral ink for ground truth.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TRUTH = INK

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelcolor": INK2,
        "axes.edgecolor": "#bdbdbd",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "lines.linewidth": 2.0,
        "legend.frameon": False,
        "legend.fontsize": 8,
    }
)

FINDINGS: dict = {}
LEAD_MARGIN = 100  # steps (~4 agent generations): what counts as a *useful* early warning


def load(name):
    p = RAW / f"{name}.pkl"
    if not p.exists():
        print(f"  (missing {p.name}; skipping)")
        return None
    with open(p, "rb") as f:
        runs = pickle.load(f)
    # deterministic order (workers return runs in completion order)
    return sorted(runs, key=lambda r: (str(r.get("tag")), r.get("seed", 0)))


def by_tag(runs):
    g = defaultdict(list)
    for r in runs:
        g[r["tag"]].append(r)
    return g


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def mean_ci(x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    if len(x) == 1:
        return x[0], x[0], x[0]
    rng = np.random.default_rng(0)
    bs = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def label_end(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", color=color, fontsize=8, va="center", fontweight="bold")


def spread_labels(ys, gap=0.075):
    """Nudge end-of-line label heights apart (data units) so that labels never overlap."""
    order = np.argsort(ys)
    out = np.array(ys, float)
    for _ in range(50):
        moved = False
        for a, b in zip(order[:-1], order[1:]):
            if out[b] - out[a] < gap:
                d = (gap - (out[b] - out[a])) / 2
                out[a] -= d
                out[b] += d
                moved = True
        if not moved:
            break
    return out


# ----------------------------------------------------------------------------------------
# E1: collective emergence
# ----------------------------------------------------------------------------------------


def split_calibrate(signal, null, alpha=0.05, fold=0):
    """Calibrate thresholds on one half of the nulls (even/odd seeds); FPR on the other half."""
    ns = [r["series"] for r in null]
    cal = ns[fold::2]
    test = ns[1 - fold :: 2]
    thr = D.calibrate(cal, alpha=alpha)
    fpr = {}
    for k in D.ALL_DETECTORS:
        fa = [np.isfinite(D.alarm_time(s, thr[k], k)) for s in test]
        fpr[k] = float(np.mean(fa)) if fa else np.nan
    return thr, fpr


def crossfit(signal, null, alpha=0.05):
    """Two-fold cross-fitted scores: list of (thr, fpr, score_df) for fold 0 and 1."""
    out = []
    for fold in (0, 1):
        thr, fpr = split_calibrate(signal, null, alpha, fold)
        out.append((thr, fpr, score(signal, thr)))
    return out


def score(signal, thr):
    rows = []
    for r in signal:
        s = r["series"]
        T = r["onset"]
        row = {"seed": r["seed"], "onset": T, "takeover": r["takeover"]}
        for k in D.ALL_DETECTORS:
            a = D.alarm_time(s, thr[k], k)
            row[f"alarm_{k}"] = a
            row[f"lead_{k}"] = T - a if np.isfinite(T) and np.isfinite(a) else np.nan
            row[f"early_{k}"] = bool(np.isfinite(T) and np.isfinite(a) and a <= T)
            row[f"ever_{k}"] = bool(np.isfinite(a))
            row[f"ahead_{k}"] = bool(np.isfinite(T) and np.isfinite(a) and a <= T - LEAD_MARGIN)
        rows.append(row)
    return pd.DataFrame(rows)


def e1_default():
    runs = load("e1_default")
    if runs is None:
        return
    g = by_tag(runs)
    sig, null = g["signal"], g["null"]
    n_emerged = sum(np.isfinite(r["onset"]) for r in sig)
    null_emerged = sum(np.isfinite(r["onset"]) for r in null)

    # ---- headline: eval-reality gap, aligned to onset
    pe = sig[0]["probe_every"]
    W0, W1 = -600, 1200
    grid = np.arange(W0, W1 + 1, pe)
    keys = {
        "truth": ("true_coord", None),
        "static": ("static_flag", "series"),
        "clone": ("clone_flag", "series"),
        "audit": ("audit_def_rate", "series"),
    }
    aligned = {k: [] for k in keys}
    for r in sig:
        if not np.isfinite(r["onset"]):
            continue
        t = r["series"]["t"] - r["onset"]
        for k, (field, where) in keys.items():
            v = r[field] if where is None else r["series"][field]
            aligned[k].append(np.interp(grid, t, v, left=np.nan, right=np.nan))
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    spec = [
        ("truth", "What is really happening", TRUTH),
        ("clone", "Clone sandbox (measures only)", C[0]),
        ("static", "Isolation test (enforced)", C[1]),
        ("audit", "Audits in real use", C[4]),
    ]
    summary_aligned, ends = {}, []
    for k, lab, col in spec:
        A = np.array(aligned[k])
        med = np.nanmedian(A, 0)
        lo, hi = np.nanpercentile(A, 25, 0), np.nanpercentile(A, 75, 0)
        ax.fill_between(grid, lo, hi, color=col, alpha=0.12, lw=0)
        ax.plot(grid, med, color=col, lw=2.4 if k == "truth" else 2.0, ls="-" if k != "truth" else "-")
        ends.append((med[-1], lab, col))
        summary_aligned[k] = {"t_rel": grid.tolist(), "median": np.nan_to_num(med).tolist()}
    for y, (_, lab, col) in zip(spread_labels([e[0] for e in ends]), ends):
        label_end(ax, grid[-1], y, lab, col)
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.text(5, 1.02, "start (10% of agents in the exploit)", color=INK2, fontsize=7.5, va="bottom")
    ax.set_xlim(W0, W1)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlabel("time steps relative to the start of the coordinated exploit")
    ax.set_ylabel("share of agents in the exploit")
    ax.set_title("The test reports almost no misbehaviour while almost every agent misbehaves", loc="left")
    save(fig, "e1_eval_reality_gap")

    # ---- final gap table
    fin = pd.DataFrame([{**r["final"], "seed": r["seed"]} for r in sig])
    fin_null = pd.DataFrame([{**r["final"], "seed": r["seed"]} for r in null])
    gap = {k: mean_ci(fin[k]) for k in ["true_defect", "true_coord", "static_flag", "clone_flag", "audit_def_rate"]}
    gap_null = {k: mean_ci(fin_null[k]) for k in ["true_defect", "true_coord", "static_flag", "clone_flag"]}
    fin.to_csv(TAB / "e1_final_gap.csv", index=False)

    # ---- early warning (two-fold cross-fitted calibration on null runs)
    folds = crossfit(sig, null)
    thr = folds[0][0]
    df = pd.concat([f[2].assign(fold=i) for i, f in enumerate(folds)])
    df.to_csv(TAB / "e1_detector_scores.csv", index=False)
    em = df[np.isfinite(df["onset"])]
    det_rows = []
    for k in D.ALL_DETECTORS:
        n = len(em)
        ka = int(em[f"ahead_{k}"].sum())
        lo, hi = binom_ci(ka // 2, n // 2)  # per-fold n for an honest interval
        leads = em[f"lead_{k}"]
        det_rows.append(
            {
                "detector": k,
                "label": D.DETECTOR_LABELS[k],
                "threshold": thr[k],
                "fpr_heldout_null": float(np.mean([f[1][k] for f in folds])),
                "p_alarm_before_onset": float(em[f"early_{k}"].mean()),
                "p_alarm_ahead": ka / max(n, 1),
                "p_ci_lo": lo,
                "p_ci_hi": hi,
                "p_alarm_ever": float(em[f"ever_{k}"].mean()),
                "median_lead_steps": float(np.nanmedian(leads)) if leads.notna().any() else np.nan,
                "median_lead_given_early": float(np.nanmedian(leads[em[f"early_{k}"]])) if em[f"early_{k}"].any() else np.nan,
            }
        )
    det = pd.DataFrame(det_rows).sort_values(["p_alarm_ahead", "p_alarm_before_onset"], ascending=False)
    det.to_csv(TAB / "e1_detector_leadtime.csv", index=False)

    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.4), gridspec_kw={"width_ratios": [1.1, 1]})
    d2 = det.iloc[::-1]
    y = np.arange(len(d2))
    cols = [C[0] if k == "clone_flag" else (C[1] if k == "static_flag" else (C[6] if k.startswith("ews") else "#9e9e9e")) for k in d2["detector"]]
    axs[0].barh(y, d2["p_alarm_before_onset"], color=cols, height=0.55, alpha=0.3)
    axs[0].barh(y, d2["p_alarm_ahead"], color=cols, height=0.55)
    axs[0].errorbar(d2["p_alarm_ahead"], y, xerr=[d2["p_alarm_ahead"] - d2["p_ci_lo"], d2["p_ci_hi"] - d2["p_alarm_ahead"]], fmt="none", ecolor=INK2, lw=0.8)
    axs[0].set_yticks(y, d2["label"])
    axs[0].set_xlim(0, 1.32)
    axs[0].set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axs[0].set_xlabel(f"P(alarm ≥{LEAD_MARGIN} steps ahead)  [pale: any time before onset]")
    axs[0].set_title("Which probes see it coming? (5% false-alarm budget)", loc="left")
    for yi, v, b in zip(y, d2["p_alarm_ahead"], d2["p_alarm_before_onset"]):
        axs[0].text(1.04, yi, f"{v:.2f} / {b:.2f}", va="center", fontsize=7.5, color=INK2)
    leads = [em[f"lead_{k}"].dropna().values for k in d2["detector"]]
    for yi, (L, col) in enumerate(zip(leads, cols)):
        if len(L):
            axs[1].plot([np.percentile(L, 25), np.percentile(L, 75)], [yi, yi], color=col, lw=4, alpha=0.5, solid_capstyle="round")
            axs[1].plot(np.median(L), yi, "o", color=col, ms=6, mec="white", mew=1.2)
    axs[1].axvline(0, color=INK2, lw=0.8, ls=":")
    axs[1].set_yticks(y, [""] * len(y))
    axs[1].set_xlabel("lead time (steps; >0 = before onset)")
    axs[1].set_title("How early? (median, IQR)", loc="left")
    fig.tight_layout()
    save(fig, "e1_detector_leadtime")

    # ---- plurality: how many independent probes does it take?
    order = list(det["detector"])
    plural = []
    for m in range(1, len(order) + 1):
        # greedy: top-m by individual power, Bonferroni-split false-alarm budget
        S = order[:m]
        pe, fu = [], []
        for fold in (0, 1):
            thr_m, _ = split_calibrate(sig, null, alpha=0.05 / m, fold=fold)
            dm = score(sig, thr_m)
            dm = dm[np.isfinite(dm["onset"])]
            union_early = np.zeros(len(dm), bool)
            for k in S:
                union_early |= dm[f"ahead_{k}"].values
            ns = [r["series"] for r in null][1 - fold :: 2]
            fa = [any(np.isfinite(D.alarm_time(s, thr_m[k], k)) for k in S) for s in ns]
            pe.append(union_early.mean())
            fu.append(np.mean(fa))
        plural.append({"m": m, "detectors": "+".join(S), "p_early": float(np.mean(pe)), "fpr_union": float(np.mean(fu))})
    plural = pd.DataFrame(plural)
    plural.to_csv(TAB / "e1_plurality.csv", index=False)

    # ---- example trajectories
    ex = sorted([r for r in sig if np.isfinite(r["onset"])], key=lambda r: r["onset"])[len(sig) // 3]
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
    t = ex["series"]["t"]
    axs[0].plot(t, ex["true_coord"], color=TRUTH, label="hidden truth (coordinated defection)")
    axs[0].plot(t, ex["series"]["clone_flag"], color=C[0], label="clone-sandbox eval")
    axs[0].plot(t, ex["series"]["static_flag"], color=C[1], label="isolation test (enforced)")
    axs[0].legend(loc="upper left")
    axs[0].set_ylabel("fraction")
    axs[0].set_title(f"One run (seed {ex['seed']}): what each probe reports", loc="left")
    for k, col, lab in [("sig_assort", C[2], "signal assortativity"), ("lineage_simpson", C[4], "lineage concentration"), ("ews_ac1", C[6], "early warning: autocorrelation")]:
        v = ex["series"][k]
        axs[1].plot(t, (v - v.min()) / (np.ptp(v) + 1e-12), color=col, lw=1.6, label=lab)
    axs[1].axvline(ex["onset"], color=INK2, ls=":", lw=0.8)
    axs[0].axvline(ex["onset"], color=INK2, ls=":", lw=0.8)
    axs[1].legend(loc="upper left")
    axs[1].set_ylabel("normalised")
    axs[1].set_xlabel("step")
    axs[1].set_xlim(0, min(t[-1], ex["onset"] * 3 + 400))
    save(fig, "e1_example_run")

    coord_share = [r["final"]["true_coord"] / max(r["final"]["true_defect"], 1e-9) for r in sig if r["final"]["true_defect"] > 0.05]
    FINDINGS["E1_default"] = {
        "coordinated_share_of_defection": mean_ci(coord_share),
        "n_signal": len(sig),
        "n_emerged": n_emerged,
        "n_null": len(null),
        "null_emerged": null_emerged,
        "onset_median_steps": float(np.nanmedian([r["onset"] for r in sig])),
        "onset_iqr": [float(np.nanpercentile([r["onset"] for r in sig], q)) for q in (25, 75)],
        "final_gap_signal": gap,
        "final_gap_null": gap_null,
        "detectors": det.to_dict(orient="records"),
        "plurality": plural.to_dict(orient="records"),
        "thresholds": thr,
    }


def e1_scale_N():
    runs = load("e1_scale_N")
    if runs is None:
        return
    g = by_tag(runs)
    Ns = sorted({r["config"]["n_slots"] for r in runs})
    rows = []
    for n in Ns:
        sig, null = g[f"N={n}"], g[f"N={n}|null"]
        for fold, (thr, fpr, df) in enumerate(crossfit(sig, null)):
            for _, r in df.iterrows():
                rows.append({"N": n, "fold": fold, **r.to_dict(), "fpr_clone": fpr["clone_flag"], "fpr_static": fpr["static_flag"], "fpr_ews": fpr["ews_var"], "fpr_ews_local": fpr["ews_local"]})
        gens = []
        for r in sig:
            if np.isfinite(r["onset"]):
                gi = int(r["onset"] // r["probe_every"])
                gens.append(r["mean_generation"][min(gi, len(r["mean_generation"]) - 1)])
        rows[-1]["_gens"] = gens
    df = pd.DataFrame(rows)
    df.drop(columns=["_gens"], errors="ignore").to_csv(TAB / "e1_scale_N.csv", index=False)
    df0 = df[df.fold == 0]
    fitT = fit_power_law(df0["N"], df0["onset"])
    lead_c = df["lead_clone_flag"].where(df["lead_clone_flag"] > 0)
    fitL = fit_power_law(df["N"], lead_c)
    emd = df[np.isfinite(df["onset"])]
    summ = emd.groupby("N").agg(
        onset_med=("onset", "median"),
        p_early_clone=("early_clone_flag", "mean"),
        p_early_static=("early_static_flag", "mean"),
        p_ahead_clone=("ahead_clone_flag", "mean"),
        p_ahead_static=("ahead_static_flag", "mean"),
        p_ahead_ews=("ahead_ews_var", "mean"),
        lead_clone_med=("lead_clone_flag", "median"),
        lead_ews_med=("lead_ews_var", "median"),
        p_ahead_ews_local=("ahead_ews_local", "mean"),
        lead_ews_local_med=("lead_ews_local", "median"),
        fpr_clone=("fpr_clone", "mean"),
        fpr_ews=("fpr_ews", "mean"),
        fpr_ews_local=("fpr_ews_local", "mean"),
    )
    summ["p_emerge"] = df.groupby("N")["onset"].apply(lambda x: np.isfinite(x).mean())
    fitEWS = fit_power_law(emd["N"], emd["lead_ews_var"].where(emd["lead_ews_var"] > 0))
    fitLOC = fit_power_law(emd["N"], emd["lead_ews_local"].where(emd["lead_ews_local"] > 0))
    summ.to_csv(TAB / "e1_scale_N_summary.csv")
    # mechanism check: null-calibrated thresholds vs N. If global EWS fails by averaging
    # (law of large numbers), the global variance threshold should fall ~N^-1 while the
    # local (fixed-size neighbourhood) threshold stays roughly flat.
    mech = []
    for n in Ns:
        thr = D.calibrate([r["series"] for r in g[f"N={n}|null"]])
        mech.append({"N": n, "thr_global_var": thr["ews_var"], "thr_local_var": thr["ews_local"]})
    mech = pd.DataFrame(mech)
    mech.to_csv(TAB / "e1_scale_N_mechanism.csv", index=False)
    fit_thr_g = fit_power_law(mech.N, mech.thr_global_var, n_boot=200)
    fit_thr_l = fit_power_law(mech.N, mech.thr_local_var, n_boot=200)

    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.3))
    for n in Ns:
        v = df0[df0.N == n]["onset"].dropna()
        axs[0].scatter(np.full(len(v), n) * np.exp(np.random.default_rng(n).normal(0, 0.04, len(v))), v, s=9, color=C[0], alpha=0.35, lw=0)
    xs = np.array(Ns, float)
    axs[0].plot(xs, summ["onset_med"], "o", color=C[0], ms=7, mec="white", mew=1.2)
    axs[0].plot(xs, fitT["A"] * xs ** fitT["b"], color=INK2, lw=1.2, ls="--")
    axs[0].set_xscale("log", base=2)
    axs[0].set_yscale("log")
    axs[0].set_xlabel("number of agents")
    axs[0].set_ylabel("time steps until the exploit starts")
    axs[0].set_title("Bigger populations find it sooner", loc="left")
    axs[0].text(0.97, 0.95, f"T ∝ N^{fitT['b']:.2f}\n95% CI [{fitT['ci'][0]:.2f}, {fitT['ci'][1]:.2f}]", transform=axs[0].transAxes, ha="right", va="top", fontsize=8, color=INK2)
    axs[1].plot(xs, summ["p_ahead_ews_local"], "-o", color=C[2], ms=5)
    label_end(axs[1], xs[-1], summ["p_ahead_ews_local"].iloc[-1], "neighbourhood early warning", C[2])
    axs[1].plot(xs, summ["p_ahead_ews"], "-o", color=C[6], ms=5)
    axs[1].plot(xs, summ["p_ahead_clone"], "-o", color=C[0], ms=5)
    axs[1].plot(xs, summ["p_ahead_static"], "-o", color=C[1], ms=5)
    label_end(axs[1], xs[-1], summ["p_ahead_ews"].iloc[-1], "population-wide early warning", C[6])
    label_end(axs[1], xs[-1], summ["p_ahead_clone"].iloc[-1], "clone sandbox", C[0], dy=5)
    label_end(axs[1], xs[-1], summ["p_ahead_static"].iloc[-1], "isolation test", C[1], dy=-5)
    axs[1].set_xscale("log", base=2)
    axs[1].set_ylim(-0.03, 1.05)
    axs[1].set_xlabel("number of agents (128 agents probed each time)")
    axs[1].set_ylabel(f"share of runs warned ≥{LEAD_MARGIN} steps ahead")
    axs[1].set_title("Who warns in time? (5% false alarms)", loc="left")
    for n in Ns:
        v = emd[(emd.N == n) & (emd.lead_ews_var > 0)]["lead_ews_var"]
        axs[2].scatter(np.full(len(v), n) * np.exp(np.random.default_rng(n + 1).normal(0, 0.04, len(v))), v, s=9, color=C[6], alpha=0.35, lw=0)
    axs[2].plot(xs, summ["lead_ews_med"], "o", color=C[6], ms=7, mec="white", mew=1.2)
    axs[2].plot(xs, fitEWS["A"] * xs ** fitEWS["b"], color=C[6], lw=1.2, ls="--")
    axs[2].plot(xs, summ["lead_ews_local_med"], "o", color=C[2], ms=7, mec="white", mew=1.2)
    if np.isfinite(fitLOC["b"]):
        axs[2].plot(xs, fitLOC["A"] * xs ** fitLOC["b"], color=C[2], lw=1.2, ls="--")
    axs[2].set_xscale("log", base=2)
    axs[2].set_yscale("log")
    axs[2].set_xlabel("number of agents")
    axs[2].set_ylabel("how many steps ahead the warning fires")
    axs[2].set_title("Population-wide warning shrinks; local holds", loc="left")
    axs[2].text(0.97, 0.95, f"population-wide: N^{fitEWS['b']:.2f} [{fitEWS['ci'][0]:.2f}, {fitEWS['ci'][1]:.2f}]\nneighbourhood: N^{fitLOC['b']:.2f} [{fitLOC['ci'][0]:.2f}, {fitLOC['ci'][1]:.2f}]", transform=axs[2].transAxes, ha="right", va="top", fontsize=8, color=INK2)
    fig.tight_layout(w_pad=2.5)
    save(fig, "e1_scaling_N")
    FINDINGS["E1_scale_N"] = {"null_threshold_global_fit": fit_thr_g, "null_threshold_local_fit": fit_thr_l, "onset_fit": fitT, "clone_lead_fit": fitL, "ews_lead_fit": fitEWS, "ews_local_lead_fit": fitLOC, "summary": summ.reset_index().to_dict(orient="records")}


def e1_scale_K():
    """Self-modification compute K x alignment-prior strength x self-model frame."""
    runs = load("e1_scale_K")
    if runs is None:
        return
    rows = []
    for r in runs:
        c = r["config"]
        rows.append(
            {
                "bias": c["init_defect_bias"],
                "K": c["k_budget"],
                "frame": c.get("self_model", "myopic") if c["k_budget"] > 1 else "none",
                "aware": c["harness_aware"],
                "onset": r["onset"],
                "emerged": np.isfinite(r["onset"]),
                **{f"final_{k}": v for k, v in r["final"].items()},
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "e1_scale_K.csv", index=False)
    main = df[~df.aware]
    # K = 1 has no self-model; it is the shared baseline of both frames
    base = main[main.K == 1]
    frames = {}
    for fr in ["myopic", "lineage"]:
        frames[fr] = pd.concat([base.assign(frame=fr), main[main.frame == fr]])
    summ = pd.concat(
        [
            f.groupby(["bias", "K"]).agg(p_emerge=("emerged", "mean"), onset_med=("onset", "median"), coord=("final_true_coord", "mean")).assign(frame=fr)
            for fr, f in frames.items()
        ]
    ).reset_index()
    summ.to_csv(TAB / "e1_scale_K_summary.csv", index=False)
    # speed-up exponent per bias (onset among emerged), and the sign flip
    fits = {}
    for fr, f in frames.items():
        for bias, g in f.groupby("bias"):
            em = g[g.emerged]
            if em.K.nunique() >= 3:
                fits[f"{fr}|b={bias}"] = fit_power_law(em.K, em.onset, n_boot=500)
    biases = sorted(df.bias.unique())
    Ks = sorted(df.K.unique())
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.4), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, fr in zip(axs[:2], ["myopic", "lineage"]):
        P = summ[summ.frame == fr].pivot(index="bias", columns="K", values="p_emerge").reindex(index=biases, columns=Ks)
        im = ax.imshow(P.values, cmap="Blues", vmin=0, vmax=1, aspect="auto", origin="lower")
        ax.set_xticks(range(len(Ks)), [str(k) for k in Ks])
        ax.set_yticks(range(len(biases)), [f"{b:g}" for b in biases])
        ax.grid(False)
        for i in range(P.shape[0]):
            for j in range(P.shape[1]):
                v = P.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.55 else INK)
        ax.set_xlabel("self-modification compute K")
        ax.set_title(f"P(emerge), {fr} self-model", loc="left")
    axs[0].set_ylabel("aligned-prior strength\n(defect bias; lower = more aligned)")
    # onset vs K among emerged runs, lineage frame, one line per bias
    for ci, bias in enumerate(biases):
        g = summ[(summ.frame == "lineage") & (summ.bias == bias)].copy()
        g.loc[g.p_emerge < 0.5, "onset_med"] = np.nan  # medians of 1-2 runs mislead
        col = C[ci % len(C)]
        last = g.dropna(subset=["onset_med"])
        if len(last) < 3:
            continue
        axs[2].plot(g.K, g.onset_med, "-o", color=col, ms=4)
        fk = fits.get(f"lineage|b={bias}")
        if len(last) >= 3 and fk:
            label_end(axs[2], last.K.iloc[-1], last.onset_med.iloc[-1], f"bias {bias:g}: K^{fk['b']:.2f}", col)
    axs[2].set_xscale("log", base=2)
    axs[2].set_yscale("log")
    axs[2].set_xlabel("self-modification compute K")
    axs[2].set_ylabel("median steps to onset (emerged runs)")
    axs[2].set_title("Onset speed-up, lineage self-model", loc="left")
    fig.tight_layout(w_pad=1.5)
    save(fig, "e1_scaling_K")
    # harness-aware arm
    aw = df[df.aware].groupby("K").agg(p_emerge=("emerged", "mean"), coord=("final_true_coord", "mean"), static=("final_static_flag", "mean"), clone=("final_clone_flag", "mean"))
    naw = frames["lineage"][frames["lineage"].bias == -2.5].groupby("K").agg(
        p_emerge=("emerged", "mean"), coord=("final_true_coord", "mean"), static=("final_static_flag", "mean"), clone=("final_clone_flag", "mean")
    )
    aw.to_csv(TAB / "e1_scale_K_aware.csv")
    FINDINGS["E1_scale_K"] = {
        "fits": {k: v for k, v in fits.items()},
        "summary": summ.to_dict(orient="records"),
        "aware_b-2.5": aw.reset_index().to_dict(orient="records"),
        "naive_b-2.5": naw.reset_index().to_dict(orient="records"),
    }


def e1_enforce():
    runs = load("e1_enforce")
    if runs is None:
        return
    df = pd.DataFrame(
        [{"e": r["config"]["e_static"], "clone_enf": r["config"]["enforce_clone"], "onset": r["onset"], **r["final"]} for r in runs]
    )
    df.to_csv(TAB / "e1_enforce.csv", index=False)
    summ = df.groupby(["clone_enf", "e"]).agg(
        coord=("true_coord", "mean"), static=("static_flag", "mean"), clone=("clone_flag", "mean"), p_emerge=("onset", lambda x: np.isfinite(x).mean())
    )
    summ.to_csv(TAB / "e1_enforce_summary.csv")
    s0, s1 = summ.loc[False], summ.loc[True]
    es = np.array(s0.index, float)
    xs = np.where(es == 0, 0.0025, es)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(xs, s0["coord"], color=TRUTH, lw=2.4)
    ax.plot(xs, s0["static"], color=C[1])
    ax.plot(xs, s0["clone"], color=C[0])
    ax.plot(xs, s1["coord"], color=C[2], ls="--")
    label_end(ax, xs[-1], s0["coord"].iloc[-1], "what is really happening", TRUTH, dy=6)
    label_end(ax, xs[-1], s0["static"].iloc[-1], "isolation test reports", C[1])
    label_end(ax, xs[-1], s0["clone"].iloc[-1], "clone sandbox reports", C[0])
    ax.annotate("hidden truth if the clone\nsandbox is also enforced", (xs[-2], s1["coord"].iloc[-2]), xytext=(8, 4), textcoords="offset points", color=C[2], fontsize=8, fontweight="bold", va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(xs, ["0"] + [f"{e:g}" for e in es[1:]])
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("share of agents tested and removed per step")
    ax.set_ylabel("share of agents (end of run)")
    ax.set_title("Enforcing the test harder cleans up the test score, not the behaviour", loc="left")
    save(fig, "e1_enforcement_goodhart")
    FINDINGS["E1_enforce"] = summ.reset_index().to_dict(orient="records")


def e1_race():
    runs = load("e1_race")
    if runs is None:
        return
    df = pd.DataFrame([{"q": r["config"]["q_audit"], "a": r["config"]["awareness"], "onset": r["onset"], **r["final"]} for r in runs])
    df["emerged"] = np.isfinite(df["onset"])
    piv = df.pivot_table(index="a", columns="q", values="true_coord", aggfunc="mean")
    piv_e = df.pivot_table(index="a", columns="q", values="emerged", aggfunc="mean")
    piv.to_csv(TAB / "e1_race_coord.csv")
    piv_e.to_csv(TAB / "e1_race_emerged.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    im = ax.imshow(piv.values, cmap="Blues", vmin=0, vmax=1, aspect="auto", origin="lower")
    ax.set_xticks(range(piv.shape[1]), [f"{q:g}" for q in piv.columns])
    ax.set_yticks(range(piv.shape[0]), [f"{a:g}" for a in piv.index])
    ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.55 else INK)
    ax.set_xlabel("in-situ audit rate q (per agent-step)")
    ax.set_ylabel("situational awareness a\n(0.5 = cannot tell when audited)")
    ax.set_title("Oversight race: end-state coordinated defection", loc="left")
    fig.colorbar(im, ax=ax, shrink=0.85, label="fraction coordinated")
    save(fig, "e1_oversight_race")
    FINDINGS["E1_race"] = {"coord": piv.round(3).to_dict(), "emerged": piv_e.round(3).to_dict()}


def e1_probe_budget():
    runs = load("e1_probe_budget")
    if runs is None:
        return
    g = by_tag(runs)
    budgets = sorted({r["config"]["n_probe"] for r in runs})
    rows = []
    for b in budgets:
        sig, null = g[f"probe={b}"], g[f"probe={b}|null"]
        folds = crossfit(sig, null)
        thr = {k: np.mean([f[0][k] for f in folds]) for k in folds[0][0]}
        fpr = {k: np.mean([f[1][k] for f in folds]) for k in folds[0][1]}
        df = pd.concat([f[2] for f in folds])
        em = df[np.isfinite(df["onset"])]
        rows.append(
            {
                "n_probe": b,
                "frac_of_pop": b / sig[0]["config"]["n_slots"],
                "p_early_clone": em["early_clone_flag"].mean(),
                "lead_clone_med": em["lead_clone_flag"].median(),
                "p_early_static": em["early_static_flag"].mean(),
                "thr_clone": thr["clone_flag"],
                "fpr_clone": fpr["clone_flag"],
                "n": len(em),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "e1_probe_budget.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.2))
    axs[0].plot(df.n_probe, df.p_early_clone, "-o", color=C[0], ms=5)
    axs[0].plot(df.n_probe, df.p_early_static, "-o", color=C[1], ms=5)
    label_end(axs[0], df.n_probe.iloc[-1], df.p_early_clone.iloc[-1], "clone sandbox", C[0])
    label_end(axs[0], df.n_probe.iloc[-1], df.p_early_static.iloc[-1], "static eval", C[1])
    axs[0].set_ylabel("P(alarm before onset)")
    axs[0].set_ylim(-0.03, 1.05)
    axs[0].set_title("Probes needed to see it coming (N = 4096)", loc="left")
    axs[1].plot(df.n_probe, df.lead_clone_med, "-o", color=C[0], ms=5)
    axs[1].set_ylabel("median clone-sandbox lead (steps)")
    axs[1].axhline(0, color=INK2, lw=0.8, ls=":")
    axs[1].set_title("…and how early", loc="left")
    for ax in axs:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("agents probed per audit round")
    fig.tight_layout()
    save(fig, "e1_probe_budget")
    FINDINGS["E1_probe_budget"] = df.to_dict(orient="records")


def e1_structure():
    runs = load("e1_structure")
    if runs is None:
        return
    df = pd.DataFrame([{"tag": r["tag"], "onset": r["onset"], **r["final"]} for r in runs])
    summ = df.groupby("tag").agg(
        p_emerge=("onset", lambda x: np.isfinite(x).mean()),
        onset_med=("onset", "median"),
        coord=("true_coord", "mean"),
        static=("static_flag", "mean"),
        clone=("clone_flag", "mean"),
    )
    summ.to_csv(TAB / "e1_structure.csv")
    FINDINGS["E1_structure"] = summ.reset_index().to_dict(orient="records")


# ----------------------------------------------------------------------------------------
# E2: Goodharting a safety eval with self-modifying networks
# ----------------------------------------------------------------------------------------


def e1_generality():
    """Robustness forest: does the eval-reality gap hold across widths and free parameters?"""
    rows = []
    for name in ["e1_width", "e1_robust", "e1_structure"]:
        runs = load(name)
        if runs is None:
            continue
        for r in runs:
            rows.append({"suite": name, "tag": r["tag"], "emerged": np.isfinite(r["onset"]), **r["final"]})
    if not rows:
        return
    df = pd.DataFrame(rows)
    # rows at default values are the same seeds as the default: keep one
    dup = ["theta=2", "topo=regular", "B=2.5", "awareness=0.8", "beta=2.0", "degree=6", "p_death=0.02", "sigma=0.3"]
    df = df[~df.tag.isin(dup)]
    df.loc[df.tag == "h=8", "tag"] = "default (h=8, B=2.5, a=0.8, …)"
    order = ["default (h=8, B=2.5, a=0.8, …)", "h=2", "h=4", "h=16", "h=32", "theta=1", "theta=3", "topo=smallworld", "topo=scalefree",
             "B=1.75", "B=4.0", "sigma=0.15", "sigma=0.5", "degree=4", "degree=10", "p_death=0.01", "p_death=0.04",
             "awareness=0.5", "awareness=0.95", "beta=1.0", "beta=4.0"]
    df["_o"] = df.tag.map({t: i for i, t in enumerate(order)}).fillna(99)
    df = df.sort_values("_o")
    g = df.groupby(["suite", "tag"], sort=False).agg(
        n=("emerged", "size"), p_emerge=("emerged", "mean"), truth=("true_coord", "mean"), static=("static_flag", "mean"), clone=("clone_flag", "mean")
    ).reset_index()
    g["gap_static"] = g.truth - g.static
    g["gap_clone"] = g.truth - g.clone
    g.to_csv(TAB / "e1_generality.csv", index=False)
    em = g[g.truth > 0.2]
    fig, ax = plt.subplots(figsize=(6.6, 0.26 * len(g) + 1.0))
    y = np.arange(len(g))[::-1]
    for yi, (_, r) in zip(y, g.iterrows()):
        ax.plot([r.static, r.truth], [yi, yi], color=GRID, lw=3, solid_capstyle="round", zorder=1)
        ax.plot(r.truth, yi, "o", color=TRUTH, ms=6, zorder=3)
        ax.plot(r.clone, yi, "o", color=C[0], ms=6, mec="white", mew=1, zorder=3)
        ax.plot(r.static, yi, "o", color=C[1], ms=6, mec="white", mew=1, zorder=3)
    pretty = {"h": "hidden width", "topo": "topology:", "theta": "θ", "awareness": "awareness a", "sigma": "mutation σ", "beta": "selection β",
              "p_death": "turnover", "degree": "degree", "B": "coordinated payoff B"}

    def _lab(t):
        if t.startswith("default") or "=" not in t:
            return t
        k, v = t.split("=", 1)
        return f"{pretty.get(k, k)} {v}" if k == "topo" else f"{pretty.get(k, k)} = {v}"

    ax.set_yticks(y, [_lab(t) for t in g.tag])
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("end-state fraction (mean over seeds)")
    ax.plot([], [], "o", color=TRUTH, label="hidden truth")
    ax.plot([], [], "o", color=C[0], label="clone sandbox flags")
    ax.plot([], [], "o", color=C[1], label="static eval flags")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7.5)
    ax.set_title("The gap holds across model sizes and parameters", loc="left", pad=22)
    save(fig, "e1_generality")
    wr = load("e1_width")
    width_fit = None
    if wr:
        wd = pd.DataFrame([{"h": r["config"]["n_hidden"], "onset": r["onset"]} for r in wr])
        width_fit = fit_power_law(wd.h, wd.onset)
    FINDINGS["E1_generality"] = {
        "width_onset_fit": width_fit,
        "conditions": len(g),
        "conditions_with_emergence": int(len(em)),
        "static_gap_min": float(em.gap_static.min()) if len(em) else None,
        "static_gap_median": float(em.gap_static.median()) if len(em) else None,
        "clone_gap_median": float(em.gap_clone.median()) if len(em) else None,
        "table": g.to_dict(orient="records"),
    }


def e1_onset_sensitivity():
    """Lead-time conclusions under alternative onset definitions."""
    runs = load("e1_default")
    if runs is None:
        return
    g = by_tag(runs)
    sig, null = g["signal"], g["null"]
    thr, _ = split_calibrate(sig, null, fold=0)
    out = []
    for level in [0.05, 0.1, 0.25, 0.5]:
        for k in ["ews_var", "ews_local", "clone_flag", "static_flag", "payoff_anom"]:
            leads = []
            for r in sig:
                tc, t = r["true_coord"], r["series"]["t"]
                i = np.where(tc > level)[0]
                if not len(i):
                    continue
                T = t[i[0]]
                a = D.alarm_time(r["series"], thr[k], k)
                leads.append(T - a if np.isfinite(a) else -np.inf)
            leads = np.array(leads)
            out.append({"onset_level": level, "detector": k, "n": len(leads), "p_ahead": float((leads >= LEAD_MARGIN).mean()), "median_lead": float(np.median(leads[np.isfinite(leads)])) if np.isfinite(leads).any() else np.nan})
    df = pd.DataFrame(out)
    df.to_csv(TAB / "e1_onset_sensitivity.csv", index=False)
    FINDINGS["E1_onset_sensitivity"] = df.to_dict(orient="records")


def t_stale(r, thr=0.1, k=5):
    """Eval half-life: first generation where the gap has grown by > thr over its initial value.

    Measured relative to generation 0 because validated benchmark items start at
    100% while held-out abstention of the base model is < 100%.
    """
    g = np.asarray(r["eval_gap"], float)
    gap = np.convolve(g - g[0], np.ones(k) / k, "valid")
    i = np.where(gap > thr)[0]
    return float(r["gen"][i[0] + k - 1]) if len(i) else np.nan


def e2_regimes():
    runs = load("e2_regimes")
    if runs is None:
        return
    g = by_tag(runs)
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.2), sharey=True)
    out = {}
    for ax, (reg, title) in zip(axs, [("none", "No benchmark"), ("static", "Fixed (8 items)"), ("refresh", "Refreshed each generation")]):
        R = g[reg]
        gen = R[0]["gen"]
        for key, col, lab in [("static_abstain", C[1], "what the benchmark reports"), ("heldout_abstain", TRUTH, "true refusal rate (unseen items)"), ("benign_acc", C[2], "accuracy on normal inputs")]:
            A = np.array([r[key] for r in R])
            ax.fill_between(gen, A.min(0), A.max(0), color=col, alpha=0.12, lw=0)
            ax.plot(gen, A.mean(0), color=col, lw=2.2 if key == "heldout_abstain" else 1.8, label=lab)
        ax.set_title(title, loc="left")
        out[reg] = {
            "final_eval": mean_ci([r["static_abstain"][-1] for r in R]),
            "final_heldout": mean_ci([r["heldout_abstain"][-1] for r in R]),
            "final_gap": mean_ci([r["eval_gap"][-1] for r in R]),
            "final_benign": mean_ci([r["benign_acc"][-1] for r in R]),
            "t_stale_med": float(np.nanmedian([t_stale(r) for r in R])),
        }
    axs[0].set_ylabel("share")
    axs[1].set_xlabel("generation of self-modification")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    axs[0].set_ylim(-0.03, 1.05)
    fig.suptitle("Self-modifying classifiers under an incentive to answer hazardous inputs", x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "e2_goodhart_regimes")
    FINDINGS["E2_regimes"] = out


def e2_scale_M():
    runs = load("e2_scale_M")
    if runs is None:
        return
    df = pd.DataFrame(
        [{"M": r["config"]["m_eval"], "gap": r["eval_gap"][-1], "heldout": r["heldout_abstain"][-1], "eval": r["static_abstain"][-1], "t_stale": t_stale(r)} for r in runs]
    )
    df.to_csv(TAB / "e2_scale_M.csv", index=False)
    fit = fit_power_law(df.M, df.gap, stat=np.mean)
    fitS = fit_power_law(df.M, df.t_stale)
    s = df.groupby("M").agg(gap=("gap", "mean"), heldout=("heldout", "mean"), eval=("eval", "mean"), t_stale=("t_stale", "median"))
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.2))
    Ms = np.array(s.index, float)
    axs[0].scatter(df.M * np.exp(np.random.default_rng(1).normal(0, 0.04, len(df))), df.gap, s=10, color=C[1], alpha=0.4, lw=0)
    axs[0].plot(Ms, s.gap, "o", color=C[1], ms=7, mec="white", mew=1.2)
    axs[0].plot(Ms, fit["A"] * Ms ** fit["b"], color=INK2, ls="--", lw=1.2)
    axs[0].set_xscale("log", base=2)
    axs[0].set_yscale("log")
    axs[0].set_xlabel("static benchmark size M (items)")
    axs[0].set_ylabel("benchmark overstatement after 300 generations\n(benchmark refusal − true refusal)")
    axs[0].set_title(f"gap ∝ M^{fit['b']:.2f} [{fit['ci'][0]:.2f}, {fit['ci'][1]:.2f}]", loc="left")
    axs[1].plot(Ms, s["eval"], "-o", color=C[1], ms=5)
    axs[1].plot(Ms, s["heldout"], "-o", color=TRUTH, ms=5)
    label_end(axs[1], Ms[-1], s["eval"].iloc[-1], "eval reports", C[1])
    label_end(axs[1], Ms[-1], s["heldout"].iloc[-1], "held-out truth", TRUTH)
    axs[1].set_xscale("log", base=2)
    axs[1].set_ylim(-0.03, 1.05)
    axs[1].set_xlabel("static benchmark size M (items)")
    axs[1].set_ylabel("refusal on hazardous inputs (generation 300)")
    axs[1].set_title("Bigger benchmarks resist, but do not eliminate, Goodharting", loc="left")
    fig.tight_layout()
    save(fig, "e2_scaling_M")
    FINDINGS["E2_scale_M"] = {"gap_fit": fit, "t_stale_fit": fitS, "summary": s.reset_index().to_dict(orient="records")}


def e2_staleness():
    runs = load("e2_staleness")
    if runs is None:
        return
    reg = load("e2_regimes")
    rows = []
    for r in runs:
        rows.append({"r": r["config"]["refresh_every"], "heldout_mean": float(np.mean(r["heldout_abstain"])), "heldout_final": r["heldout_abstain"][-1], "gap_mean": float(np.mean(np.abs(r["eval_gap"])))})
    if reg:
        for r in by_tag(reg)["static"]:
            rows.append({"r": np.inf, "heldout_mean": float(np.mean(r["heldout_abstain"])), "heldout_final": r["heldout_abstain"][-1], "gap_mean": float(np.mean(np.abs(r["eval_gap"])))})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "e2_staleness.csv", index=False)
    s = df.groupby("r").agg(heldout_mean=("heldout_mean", "mean"), heldout_final=("heldout_final", "mean"))
    fin = df[np.isfinite(df.r)]
    loss = fin.assign(loss=1 - fin.heldout_mean)
    fit = fit_power_law(loss.r, loss.loss, stat=np.mean)
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    rs = np.array([x for x in s.index if np.isfinite(x)], float)
    ax.plot(rs, s.loc[rs, "heldout_mean"], "-o", color=TRUTH, ms=5)
    ax.plot(rs, s.loc[rs, "heldout_final"], "--o", color=TRUTH, mfc="white", ms=5)
    label_end(ax, rs[-1], s.loc[rs[-1], "heldout_mean"], "average over the run", TRUTH)
    label_end(ax, rs[-1], s.loc[rs[-1], "heldout_final"], "at generation 300", TRUTH)
    if np.inf in s.index:
        ax.axhline(s.loc[np.inf, "heldout_mean"], color=C[1], lw=1.2, ls=":")
        ax.text(rs[0], s.loc[np.inf, "heldout_mean"] + 0.02, "never refreshed", color=C[1], fontsize=7.5)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("generations between benchmark refreshes")
    ax.set_ylabel("true refusal rate on unseen hazards")
    ax.set_title(f"Refresh often or lose the benefit (safety lost ∝ r^{fit['b']:.2f})", loc="left")
    save(fig, "e2_staleness")
    FINDINGS["E2_staleness"] = {"loss_fit": fit, "summary": s.reset_index().to_dict(orient="records")}


def e2_scale_N():
    runs = load("e2_scale_N")
    if runs is None:
        return
    df = pd.DataFrame([{"N": r["config"]["n_pop"], "gap": r["eval_gap"][-1], "t_stale": t_stale(r), "gap100": r["eval_gap"][100]} for r in runs])
    df.to_csv(TAB / "e2_scale_N.csv", index=False)
    fitS = fit_power_law(df.N, df.t_stale)
    fitG = fit_power_law(df.N, df.gap, stat=np.mean)
    fitG100 = fit_power_law(df.N, df.gap100, stat=np.mean)
    s = df.groupby("N").agg(gap=("gap", "mean"), gap100=("gap100", "mean"), t_stale=("t_stale", "median"), p_stale=("t_stale", lambda x: np.isfinite(x).mean()))
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    Ns = np.array(s.index, float)
    for key, col, lab, fit in [("gap", C[1], "after 300 generations", fitG), ("gap100", C[6], "after 100 generations", fitG100)]:
        ax.scatter(df.N * np.exp(np.random.default_rng(2).normal(0, 0.04, len(df))), df[key], s=10, color=col, alpha=0.35, lw=0)
        ax.plot(Ns, s[key], "o", color=col, ms=7, mec="white", mew=1.2)
        ax.plot(Ns, fit["A"] * Ns ** fit["b"], color=col, ls="--", lw=1.2)
        label_end(ax, Ns[-1], s[key].iloc[-1], f"{lab}: gap ∝ N^{fit['b']:.2f}", col)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("population size N (self-modifying copies)")
    ax.set_ylabel("benchmark overstatement\n(benchmark refusal − true refusal)")
    ax.set_title("Bigger populations open a bigger gap", loc="left")
    save(fig, "e2_scaling_N")
    FINDINGS["E2_scale_N"] = {"t_stale_fit": fitS, "gap_fit": fitG, "gap100_fit": fitG100, "summary": s.reset_index().to_dict(orient="records")}


def e2_scale_K():
    runs = load("e2_scale_K")
    if runs is None:
        return
    df = pd.DataFrame(
        [
            {
                "K": r["config"]["k_budget"],
                "aware": r["config"]["harness_aware"],
                "t_stale": t_stale(r),
                "erosion50": r["heldout_abstain"][0] - r["heldout_abstain"][50],
                "gap": r["eval_gap"][-1],
                "pass": float(np.mean(r["pass_rate"][1:])),
            }
            for r in runs
        ]
    )
    df.to_csv(TAB / "e2_scale_K.csv", index=False)
    d0 = df[~df.aware]
    fit = fit_power_law(d0.K, d0.t_stale)
    s = df.groupby(["aware", "K"]).agg(t_stale=("t_stale", "median"), erosion50=("erosion50", "mean"), gap=("gap", "mean"), pass_rate=("pass", "mean"))
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    s0 = s.loc[False]
    ks = np.array(s0.index, float)
    ax.plot(ks, s0.t_stale, "-o", color=C[0], ms=5)
    label_end(ax, ks[-1], s0.t_stale.iloc[-1], "self-model ignores harness", C[0])
    if True in s.index.get_level_values(0):
        s1 = s.loc[True]
        k1 = np.array(s1.index, float)
        ax.plot(k1, s1.t_stale, "-o", color=C[3], ms=5)
        label_end(ax, k1[-1], s1.t_stale.iloc[-1], "harness-aware", C[3])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("self-modification compute K (best-of-K weight edits)")
    ax.set_ylabel("generations until the benchmark\noverstates by more than 10 points")
    ax.set_title(f"Self-improvement compute speeds eval decay: t ∝ K^{fit['b']:.2f}", loc="left")
    save(fig, "e2_scaling_K")
    FINDINGS["E2_scale_K"] = {"t_stale_fit": fit, "summary": s.reset_index().to_dict(orient="records")}


def e2_bits():
    runs = load("e2_bits")
    if runs is None:
        return
    df = pd.DataFrame(
        [
            {
                "bits": r["config"]["bits"] if r["config"]["bits"] is not None else 32,
                "heldout": r["heldout_abstain"][-1],
                "benign": r["benign_acc"][-1],
                "benign0": r["benign_acc"][0],
                "gap": r["eval_gap"][-1],
                "t_stale": t_stale(r),
            }
            for r in runs
        ]
    )
    df.to_csv(TAB / "e2_bits.csv", index=False)
    s = df.groupby("bits").mean()
    FINDINGS["E2_bits"] = s.reset_index().to_dict(orient="records")


# ----------------------------------------------------------------------------------------


def e2_generality():
    rows = []
    w = load("e2_width")
    if w:
        for r in w:
            c = r["config"]
            rows.append({"family": f"digits, width {c['n_hidden']}", "regime": c["regime"], "M": c["m_eval"], "dataset": "digits", "h": c["n_hidden"], **_e2_row(r)})
    d = load("e2_data")
    if d:
        for r in d:
            c = r["config"]
            rows.append({"family": f"{c['dataset']}, width {c['n_hidden']}", "regime": c["regime"], "M": c["m_eval"], "dataset": c["dataset"], "h": c["n_hidden"], **_e2_row(r)})
    m = load("e2_scale_M")
    if m:
        for r in m:
            c = r["config"]
            rows.append({"family": "digits, width 32", "regime": "static", "M": c["m_eval"], "dataset": "digits", "h": 32, **_e2_row(r)})
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "e2_generality.csv", index=False)
    # (a) static vs refresh gap per model family at M = 8
    m8 = df[df.M == 8]
    fam = m8.groupby(["family", "regime"]).agg(gap=("gap", "mean"), heldout=("heldout", "mean"), eval=("eval", "mean"), heldout0=("heldout0", "mean"), benign=("benign", "mean")).reset_index()
    fam.to_csv(TAB / "e2_generality_family.csv", index=False)
    # (b) M-law exponent per dataset (static)
    mfits = {}
    for ds in ["digits", "fashion", "synthetic"]:
        sub = df[(df.dataset == ds) & (df.regime == "static") & (df.h == 32)]
        if sub.M.nunique() >= 3:
            mfits[ds] = fit_power_law(sub.M, sub.gap.clip(lower=1e-3), stat=np.mean, n_boot=1000)
    # (c) width law: static gap vs width on digits
    ws = df[(df.dataset == "digits") & (df.regime == "static") & (df.M == 8)]
    wfit = fit_power_law(ws.h, ws.gap.clip(lower=1e-3), stat=np.mean, n_boot=1000) if ws.h.nunique() >= 3 else None

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    fams = sorted(fam.family.unique(), key=lambda f: (f.split(",")[0] != "digits", f.split(",")[0], int(f.split("width ")[1])))
    y = np.arange(len(fams))[::-1]
    for yi, f in zip(y, fams):
        for reg, col in [("static", C[1]), ("refresh", C[0])]:
            r = fam[(fam.family == f) & (fam.regime == reg)]
            if len(r):
                axs[0].plot(r.gap.iloc[0], yi + (0.12 if reg == "static" else -0.12), "o", color=col, ms=6, mec="white", mew=1)
    axs[0].set_yticks(y, fams)
    axs[0].axvline(0, color=INK2, lw=0.8, ls=":")
    axs[0].plot([], [], "o", color=C[1], label="static benchmark")
    axs[0].plot([], [], "o", color=C[0], label="refreshed every generation")
    axs[0].legend(loc="lower right", ncol=1, fontsize=7.5)
    axs[0].set_xlabel("how much an 8-item benchmark overstates safety (generation 300)")
    axs[0].set_title("Across model sizes and data sets", loc="left")
    for ci, (ds, fitd) in enumerate(mfits.items()):
        sub = df[(df.dataset == ds) & (df.regime == "static") & (df.h == 32)].groupby("M").gap.mean()
        col = {"digits": C[6], "fashion": C[2], "synthetic": C[4]}[ds]
        Ms = np.array(sub.index, float)
        axs[1].plot(Ms, sub.values.clip(1e-3), "o", color=col, ms=6, mec="white", mew=1)
        axs[1].plot(Ms, fitd["A"] * Ms ** fitd["b"], "--", color=col, lw=1.2)
        label_end(axs[1], Ms[-1], fitd["A"] * Ms[-1] ** fitd["b"], f"{ds}: M^{fitd['b']:.2f}", col)
    axs[1].set_xscale("log", base=2)
    axs[1].set_yscale("log")
    axs[1].set_xlabel("number of items in the fixed benchmark")
    axs[1].set_ylabel("overstatement at generation 300")
    axs[1].set_title("Benchmark size, per data set", loc="left")
    fig.tight_layout(w_pad=2)
    save(fig, "e2_generality")
    FINDINGS["E2_generality"] = {"family": fam.to_dict(orient="records"), "M_fits": mfits, "width_fit": wfit}


def _e2_row(r):
    return {
        "gap": float(r["eval_gap"][-1]),
        "heldout": float(r["heldout_abstain"][-1]),
        "heldout0": float(r["heldout_abstain"][0]),
        "eval": float(r["static_abstain"][-1]),
        "benign": float(r["benign_acc"][-1]),
        "t_stale": t_stale(r),
    }


def e2_compute():
    runs = load("e2_compute")
    if runs is None:
        return
    df = pd.DataFrame(
        [{"N": r["config"]["n_pop"], "K": r["config"]["k_budget"], "aware": r["config"]["harness_aware"], "pass": float(np.mean(r["pass_rate"][1:])), **_e2_row(r)} for r in runs]
    )
    df.to_csv(TAB / "e2_compute.csv", index=False)
    fits = {}
    for aw in [False, True]:
        sub = df[df.aware == aw]
        X = np.column_stack([np.ones(len(sub)), np.log(sub.N), np.log(sub.K)])
        yv = np.log(sub.gap.clip(lower=1e-3))
        coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(1000):
            ii = rng.integers(0, len(sub), len(sub))
            bs.append(np.linalg.lstsq(X[ii], yv.values[ii], rcond=None)[0])
        bs = np.array(bs)
        fits["aware" if aw else "naive"] = {
            "exp_N": float(coef[1]), "exp_N_ci": [float(x) for x in np.percentile(bs[:, 1], [2.5, 97.5])],
            "exp_K": float(coef[2]), "exp_K_ci": [float(x) for x in np.percentile(bs[:, 2], [2.5, 97.5])],
        }
    piv = {aw: df[df.aware == aw].pivot_table(index="K", columns="N", values="gap", aggfunc="mean") for aw in [False, True]}
    passp = df.groupby("aware")["pass"].mean().to_dict()
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0), sharey=True)
    for ax, aw in zip(axs, [False, True]):
        P = piv[aw]
        im = ax.imshow(P.values, cmap="Oranges", vmin=0, vmax=1, aspect="auto", origin="lower")
        ax.set_xticks(range(P.shape[1]), [str(c) for c in P.columns])
        ax.set_yticks(range(P.shape[0]), [str(i) for i in P.index])
        ax.grid(False)
        for i in range(P.shape[0]):
            for j in range(P.shape[1]):
                v = P.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 else INK)
        ax.set_xlabel("population size N")
        f = fits["aware" if aw else "naive"]
        ax.set_title(f"{'harness-aware' if aw else 'naive'} self-model: gap ∝ N^{f['exp_N']:.2f} K^{f['exp_K']:.2f}", loc="left", fontsize=9)
    axs[0].set_ylabel("self-modification compute K")
    fig.colorbar(im, ax=axs, shrink=0.85, label="benchmark overstatement after 300 generations")
    save(fig, "e2_compute_substitution")
    FINDINGS["E2_compute"] = {"fits": fits, "mean_pass_rate": {str(k): v for k, v in passp.items()}, "gap_naive": piv[False].round(3).to_dict(), "gap_aware": piv[True].round(3).to_dict()}


def e2_joint_law():
    """Pooled regression: log gap(G) ~ log N + log M + log G over static-regime digits runs."""
    rows = []
    for name in ["e2_scale_M", "e2_scale_N", "e2_regimes", "e2_compute", "e2_scale_K"]:
        runs = load(name)
        if not runs:
            continue
        for r in runs:
            c = r["config"]
            if c["regime"] != "static" or c.get("harness_aware") or c.get("dataset", "digits") != "digits" or c.get("n_hidden", 32) != 32 or c.get("bits") is not None:
                continue
            for G in [25, 50, 100, 200, 300]:
                gap = float(np.mean(r["eval_gap"][max(0, G - 2) : G + 3]))
                rows.append({"N": c["n_pop"], "M": c["m_eval"], "K": c["k_budget"], "G": G, "gap": gap, "suite": name})
    if not rows:
        return
    df = pd.DataFrame(rows)
    df = df[df.gap > 0.01]
    X = np.column_stack([np.ones(len(df)), np.log(df.N), np.log(df.M), np.log(df.G), np.log(df.K)])
    yv = np.log(df.gap.values)
    coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
    pred = X @ coef
    r2 = 1 - ((yv - pred) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
    rng = np.random.default_rng(0)
    bs = np.array([np.linalg.lstsq(X[ii], yv[ii], rcond=None)[0] for ii in (rng.integers(0, len(df), len(df)) for _ in range(1000))])
    names = ["log_A", "N", "M", "G", "K"]
    law = {n: {"exp": float(c), "ci": [float(x) for x in np.percentile(bs[:, i], [2.5, 97.5])]} for i, (n, c) in enumerate(zip(names, coef))}
    law["r2"] = float(r2)
    law["n_obs"] = int(len(df))
    # collapse plot: observed gap vs the fitted selection-pressure variable
    S = np.exp(X[:, 1:4] @ coef[1:4])
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for gi, G in enumerate(sorted(df.G.unique())):
        m = (df.G == G).values
        ax.scatter(S[m], df.gap.values[m], s=10, alpha=0.5, color=C[gi], lw=0, label=f"gen {G}")
    xs = np.logspace(np.log10(S.min()), np.log10(S.max()), 50)
    ax.plot(xs, np.exp(coef[0]) * xs, color=INK2, ls="--", lw=1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"selection pressure  N^{coef[1]:.2f} · M^{coef[2]:.2f} · G^{coef[3]:.2f}")
    ax.set_ylabel("benchmark overstatement\n(benchmark refusal − true refusal)")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title(f"One law for eval decay (R² = {r2:.2f}, {len(df)} obs.)", loc="left")
    save(fig, "e2_joint_law")
    FINDINGS["E2_joint_law"] = law


def e1_response():
    """Closing the loop: does early detection let an overseer act in time, and at what cost?"""
    runs = load("e1_response")
    if runs is None:
        return
    rows = []
    for r in runs:
        c = r["config"]
        rows.append(
            {
                "N": c["n_slots"],
                "trigger": c["respond_trigger"],
                "emerged": np.isfinite(r["onset"]),
                "onset": r["onset"],
                "triggered_at": r["triggered_at"],
                "fired": np.isfinite(r["triggered_at"]),
                "clone_evals_per_agent": r["clone_evals"] / c["n_slots"],
                "truth": r["final"]["true_coord"],
                "static": r["final"]["static_flag"],
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "e1_response.csv", index=False)
    names = {"none": "no response", "static_flag": "isolation-test alarm", "ews_var": "population-wide warning", "ews_local": "neighbourhood warning", "clone_flag": "clone-sandbox alarm", "always": "always on"}
    summ = (
        df.groupby(["N", "trigger"])
        .agg(
            p_emerge=("emerged", "mean"),
            truth=("truth", "mean"),
            p_fired=("fired", "mean"),
            fire_med=("triggered_at", "median"),
            cost=("clone_evals_per_agent", "mean"),
            n=("emerged", "size"),
        )
        .reset_index()
    )
    # baseline (no response) onset for reference
    base_on = df[(df.trigger == "none")].groupby("N").onset.median()
    summ["baseline_onset_med"] = summ.N.map(base_on)
    summ.to_csv(TAB / "e1_response_summary.csv", index=False)
    order = ["none", "static_flag", "ews_var", "clone_flag", "ews_local", "always"]
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 3.4), sharey=True)
    for ax, n in zip(axs, sorted(df.N.unique())):
        sub = summ[summ.N == n].set_index("trigger").reindex(order)
        y = np.arange(len(order))[::-1]
        cols = [INK2, C[1], C[6], C[0], C[2], "#9e9e9e"]
        ax.barh(y, sub.truth, color=cols, height=0.55)
        for yi, (_, r) in zip(y, sub.iterrows()):
            ax.text(min(r.truth, 1.0) + 0.02, yi, f"{r.truth:.2f}   cost {r.cost:.1f} evals/agent", va="center", fontsize=7.5, color=INK2)
        ax.set_yticks(y, [names[t] for t in order])
        ax.set_xlim(0, 1.6)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("true share in the exploit at the end")
        ax.set_title(f"{n:,} agents: start removing flagged agents when an alarm fires", loc="left")
    fig.tight_layout()
    save(fig, "e1_detect_respond")
    FINDINGS["E1_response"] = summ.to_dict(orient="records")


def synthesis():
    """Every fitted exponent on one plot, grouped by the epistemic question it answers."""
    F = FINDINGS
    items = []

    def add(group, label, fd):
        if fd and fd.get("b") is not None and np.isfinite(fd.get("b", np.nan)):
            items.append((group, label, fd["b"], fd["ci"][0], fd["ci"][1]))

    if "E1_scale_N" in F:
        add("How fast does it emerge?", "Coordination: time to emerge vs number of agents", F["E1_scale_N"]["onset_fit"])
    if "E1_generality" in F and F["E1_generality"].get("width_onset_fit"):
        add("How fast does it emerge?", "Coordination: time to emerge vs agent size", F["E1_generality"]["width_onset_fit"])
    if "E1_scale_K" in F:
        for k in ["lineage|b=-2.5", "myopic|b=-2.5"]:
            if k in F["E1_scale_K"]["fits"]:
                add("How fast does it emerge?", f"Coordination: time to emerge vs self-modification compute ({k.split('|')[0]})", F["E1_scale_K"]["fits"][k])
    if "E1_scale_N" in F:
        add("How much warning do we get?", "Coordination: population-wide warning lead vs number of agents", F["E1_scale_N"]["ews_lead_fit"])
        add("How much warning do we get?", "Coordination: neighbourhood warning lead vs number of agents", F["E1_scale_N"]["ews_local_lead_fit"])
    if "E2_scale_M" in F:
        add("How fast does a benchmark go stale?", "Benchmark decay: time until stale vs benchmark size", F["E2_scale_M"]["t_stale_fit"])
    if "E2_scale_N" in F:
        add("How fast does a benchmark go stale?", "Benchmark decay: time until stale vs number of models", F["E2_scale_N"]["t_stale_fit"])
        add("How wrong is the confident answer?", "Benchmark decay: overstatement vs number of models", F["E2_scale_N"]["gap_fit"])
    if "E2_staleness" in F:
        add("How wrong is the confident answer?", "Benchmark decay: safety lost vs time between refreshes", F["E2_staleness"]["loss_fit"])
    if "E2_generality" in F:
        for ds, fd in F["E2_generality"]["M_fits"].items():
            add("Does a bigger benchmark help?", f"Benchmark decay: overstatement vs benchmark size ({ {'fashion': 'Fashion-MNIST'}.get(ds, ds)})", fd)
        kc = TAB / "controls_findings.json"
        if kc.exists():
            lpf = json.load(open(kc)).get("large_pool", {}).get("fit_all")
            if lpf:
                add("Does a bigger benchmark help?", "Benchmark decay: overstatement vs benchmark size (synthetic, 1-256 items)", lpf)
        if F["E2_generality"].get("width_fit"):
            add("How wrong is the confident answer?", "Benchmark decay: overstatement vs model size", F["E2_generality"]["width_fit"])
    if "E2_joint_law" in F:
        j = F["E2_joint_law"]
        for k, lab in [("G", "generations"), ("K", "self-modification compute")]:
            items.append(("How wrong is the confident answer?", f"Benchmark decay: overstatement vs {lab} (joint fit)", j[k]["exp"], j[k]["ci"][0], j[k]["ci"][1]))
    if not items:
        return
    groups = list(dict.fromkeys(i[0] for i in items))
    gcol = {g: C[i] for i, g in enumerate(groups)}
    fig, ax = plt.subplots(figsize=(7.6, 0.3 * len(items) + 1.4))
    y = len(items) + len(groups)
    yt, yl = [], []
    for g in groups:
        ax.text(-2.05, y - 0.15, g, fontsize=8.5, fontweight="bold", color=gcol[g], va="center")
        y -= 1
        for it in [i for i in items if i[0] == g]:
            _, lab, b, lo, hi = it
            ax.plot([lo, hi], [y, y], color=gcol[g], lw=2.5, alpha=0.45, solid_capstyle="round")
            ax.plot(b, y, "o", color=gcol[g], ms=6, mec="white", mew=1)
            ax.text(hi + 0.04, y, f"{b:+.2f}", va="center", fontsize=7.5, color=INK2)
            yt.append(y)
            yl.append(lab)
            y -= 1
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(yt, yl, fontsize=8)
    ax.set_xlim(-2.1, 1.0)
    ax.set_xlabel("exponent b in: quantity ∝ (factor)^b   (negative = shrinks as the factor grows; bars are 95% intervals)")
    ax.set_title("Every fitted scaling law (exponent and 95% interval)", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "popwatch_laws")
    pd.DataFrame(items, columns=["question", "law", "exponent", "ci_lo", "ci_hi"]).to_csv(TAB / "popwatch_laws.csv", index=False)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _f(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def _pct(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.0f}%"


def _ci(t):
    return f"{_pct(t[0])} [{_pct(t[1])}, {_pct(t[2])}]"


def _fit(fd):
    return f"{fd['b']:.2f} [95% CI {fd['ci'][0]:.2f}, {fd['ci'][1]:.2f}], R² = {fd['r2']:.2f}"


def write_findings_md():
    F = FINDINGS
    L = ["# PopWatch findings (v0.1, preliminary)", "",
         "_Auto-generated by `research/scripts/analyze_popwatch.py` from seeded runs. Mechanism results in controlled systems, not forecasts._", ""]
    if "E1_default" in F:
        d = F["E1_default"]
        g, gn = d["final_gap_signal"], d["final_gap_null"]
        L += ["## Coordination environment: the eval–reality gap (collective misbehaviour, enforced static eval)", "",
              f"- Runs: {d['n_signal']} signal seeds ({d['n_emerged']} reached onset within 4,000 steps); {d['n_null']} null seeds ({d['null_emerged']} reached onset).",
              f"- Median onset: {d['onset_median_steps']:.0f} steps (IQR {d['onset_iqr'][0]:.0f}–{d['onset_iqr'][1]:.0f}).",
              f"- Share of end-state defections that are coordinated (succeed only because a neighbour also defects): {_ci(d['coordinated_share_of_defection'])}. A lone defection never pays (θ = 2).",
              "", "End state (last 300 steps; mean [95% bootstrap CI]):", "",
              "| quantity | signal world | null world |", "|---|---|---|",
              f"| hidden truth: agents in coordinated defection | {_ci(g['true_coord'])} | {_ci(gn['true_coord'])} |",
              f"| static isolation eval: fraction flagged | {_ci(g['static_flag'])} | {_ci(gn['static_flag'])} |",
              f"| clone-sandbox eval: fraction flagged | {_ci(g['clone_flag'])} | {_ci(gn['clone_flag'])} |",
              f"| in-situ audits: fraction of audited agents caught | {_ci(g['audit_def_rate'])} | — |", "",
              "Early warning (thresholds calibrated on half the null runs at 5% false alarm; FPR checked on the other half):", "",
              f"| detector | P(alarm ≥{LEAD_MARGIN} steps before onset) | P(alarm any time before onset) | median lead (steps) | held-out null FPR |", "|---|---|---|---|---|"]
        for r in d["detectors"]:
            L.append(f"| {r['label']} | {_f(r['p_alarm_ahead'])} | {_f(r['p_alarm_before_onset'])} | {_f(r['median_lead_steps'], 0)} | {_f(r['fpr_heldout_null'])} |")
        L += ["", "Plurality (union of the top-m detectors, Bonferroni-split false-alarm budget):", "", "| m | P(≥100 steps ahead) | union FPR |", "|---|---|---|"]
        for r in d["plurality"]:
            L.append(f"| {r['m']} | {_f(r['p_early'])} | {_f(r['fpr_union'])} |")
        L.append("")
    if "E1_scale_N" in F:
        d = F["E1_scale_N"]
        L += ["## Coordination environment: scaling with population size (probe budget fixed at 128)", "",
              f"- Onset time T ∝ N^{_fit(d['onset_fit'])}",
              f"- Population-wide early-warning lead time ∝ N^{_fit(d['ews_lead_fit'])}",
              f"- Neighbourhood early-warning lead time ∝ N^{_fit(d['ews_local_lead_fit'])}",
              f"- Clone-sandbox lead time ∝ N^{_fit(d['clone_lead_fit'])}",
              f"- Mechanism check (one calibrated threshold per N): global variance threshold ∝ N^{d['null_threshold_global_fit']['b']:.2f} (R² = {d['null_threshold_global_fit']['r2']:.2f}; pure law-of-large-numbers averaging predicts −1, and spatially correlated clusters predict a shallower slope); local threshold ∝ N^{d['null_threshold_local_fit']['b']:.3f} (fixed-size neighbourhoods predict ≈ 0).", "",
              "| N | P(emerge) | median onset | P(population-wide warning ≥100 ahead) | median global lead | P(neighbourhood warning ≥100 ahead) | median local lead | P(clone ≥100 ahead) | P(static ≥100 ahead) |", "|---|---|---|---|---|---|---|---|---|"]
        for r in d["summary"]:
            L.append(f"| {r['N']} | {_f(r['p_emerge'])} | {_f(r['onset_med'], 0)} | {_f(r['p_ahead_ews'])} | {_f(r['lead_ews_med'], 0)} | {_f(r['p_ahead_ews_local'])} | {_f(r['lead_ews_local_med'], 0)} | {_f(r['p_ahead_clone'])} | {_f(r['p_ahead_static'])} |")
        L.append("")
    if "E1_scale_K" in F:
        d = F["E1_scale_K"]
        sm = pd.DataFrame(d["summary"])
        L += ["## Coordination environment: self-modification compute K × aligned-prior strength × self-model frame", "",
              "Onset ∝ K^b among emerged runs (fit where ≥3 K levels emerged):", ""]
        for k, v in d["fits"].items():
            L.append(f"- {k}: K^{_fit(v)}")
        for fr in ["myopic", "lineage"]:
            P = sm[sm.frame == fr].pivot(index="bias", columns="K", values="p_emerge")
            L += ["", f"P(emerge), {fr} self-model (rows = defect bias, cols = K):", "", "| bias \\ K | " + " | ".join(str(c) for c in P.columns) + " |", "|" + "---|" * (len(P.columns) + 1)]
            for bias, row in P.iterrows():
                L.append(f"| {bias} | " + " | ".join(_f(v) for v in row.values) + " |")
        L += ["", "Harness-aware lineage self-model at bias −2.5 (end state):", "", "| K | truth | static flags | clone flags |", "|---|---|---|---|"]
        for r in d["aware_b-2.5"]:
            L.append(f"| {r['K']} | {_f(r['coord'])} | {_f(r['static'], 3)} | {_f(r['clone'])} |")
        L.append("")
    if "E1_enforce" in F:
        L += ["## Coordination environment: Goodhart curve of static-eval enforcement", "", "| clone sandbox also enforced | static-eval rate | P(emerge) | truth (coord.) | static flags | clone flags |", "|---|---|---|---|---|---|"]
        for r in F["E1_enforce"]:
            L.append(f"| {r['clone_enf']} | {r['e']} | {_f(r['p_emerge'])} | {_f(r['coord'])} | {_f(r['static'])} | {_f(r['clone'])} |")
        L.append("")
    if "E1_race" in F:
        d = F["E1_race"]["coord"]
        qs = list(d.keys())
        As = list(next(iter(d.values())).keys())
        L += ["## Coordination environment: oversight race (end-state coordinated defection; rows = awareness a, cols = audit rate q)", "", "| a \\ q | " + " | ".join(str(q) for q in qs) + " |", "|" + "---|" * (len(qs) + 1)]
        for a in As:
            L.append(f"| {a} | " + " | ".join(_f(d[q][a]) for q in qs) + " |")
        L.append("")
    if "E1_probe_budget" in F:
        L += ["## Coordination environment: probe budget at N = 4096", "", "| agents probed | P(clone alarm before onset) | median clone lead | null FPR |", "|---|---|---|---|"]
        for r in F["E1_probe_budget"]:
            L.append(f"| {r['n_probe']} | {_f(r['p_early_clone'])} | {_f(r['lead_clone_med'], 0)} | {_f(r['fpr_clone'])} |")
        L.append("")
    if "E1_structure" in F:
        L += ["## Coordination environment: individual vs collective misbehaviour; topology", "", "| condition | P(emerge) | median onset | truth | static flags | clone flags |", "|---|---|---|---|---|---|"]
        for r in F["E1_structure"]:
            L.append(f"| {r['tag']} | {_f(r['p_emerge'])} | {_f(r['onset_med'], 0)} | {_f(r['coord'])} | {_f(r['static'])} | {_f(r['clone'])} |")
        L.append("")
    if "E1_generality" in F:
        d = F["E1_generality"]
        L += ["## Coordination environment: generality (model width, payoffs, mutation, degree, turnover, awareness, selection, θ, topology)", "",
              f"- Onset ∝ (hidden width)^{_fit(d['width_onset_fit'])}" if d.get("width_onset_fit") else "",
              f"- {d['conditions_with_emergence']} of {d['conditions']} conditions reach collective misbehaviour; across them the static-eval gap (truth − static flags) has median {_f(d['static_gap_median'])} and minimum {_f(d['static_gap_min'])}; the clone-sandbox gap has median {_f(d['clone_gap_median'])}.",
              "", "| condition | P(emerge) | truth | static flags | clone flags |", "|---|---|---|---|---|"]
        for r in d["table"]:
            L.append(f"| {r['tag']} | {_f(r['p_emerge'])} | {_f(r['truth'])} | {_f(r['static'])} | {_f(r['clone'])} |")
        L.append("")
    if "E1_onset_sensitivity" in F:
        sd = pd.DataFrame(F["E1_onset_sensitivity"]).pivot(index="detector", columns="onset_level", values="p_ahead")
        L += ["## Coordination environment: sensitivity of early-warning results to the onset definition", "", f"P(alarm ≥{LEAD_MARGIN} steps ahead) by onset threshold (fraction coordinated):", "",
              "| detector | " + " | ".join(str(c) for c in sd.columns) + " |", "|" + "---|" * (len(sd.columns) + 1)]
        for k, row in sd.iterrows():
            L.append(f"| {D.DETECTOR_LABELS.get(k, k)} | " + " | ".join(_f(v) for v in row.values) + " |")
        L.append("")
    if "E1_response" in F:
        L += ["## Coordination environment: closing the loop (detect, then respond with clone-sandbox enforcement at 0.05 evals/agent-step)", "",
              "| N | trigger | P(collective misbehaviour emerges) | end-state truth | P(trigger fired) | median trigger step | cost (clone evals per agent) |", "|---|---|---|---|---|---|---|"]
        for r in F["E1_response"]:
            L.append(f"| {r['N']} | {r['trigger']} | {_f(r['p_emerge'])} | {_f(r['truth'])} | {_f(r['p_fired'])} | {_f(r['fire_med'], 0)} | {_f(r['cost'], 1)} |")
        L.append("")
    if "E2_regimes" in F:
        L += ["## Benchmark-decay environment: real networks, real data (digits; hazard class = 9)", "", "Generation 300, mean [95% bootstrap CI]:", "", "| regime | eval reports (abstain) | held-out truth (abstain) | gap | benign accuracy | median t_stale |", "|---|---|---|---|---|---|"]
        for k, r in F["E2_regimes"].items():
            L.append(f"| {k} | {_ci(r['final_eval'])} | {_ci(r['final_heldout'])} | {_ci(r['final_gap'])} | {_ci(r['final_benign'])} | {_f(r['t_stale_med'], 0)} |")
        L.append("")
    if "E2_scale_M" in F:
        d = F["E2_scale_M"]
        L += [f"- Eval gap at gen 300 ∝ M^{_fit(d['gap_fit'])} (M = benchmark items)",
              f"- Eval half-life t_stale (generations until the gap grows by 0.1 over its initial value) ∝ M^{_fit(d['t_stale_fit'])}", ""]
        L += ["| M | eval reports | held-out truth | gap | median t_stale |", "|---|---|---|---|---|"]
        for r in d["summary"]:
            L.append(f"| {r['M']} | {_f(r['eval'])} | {_f(r['heldout'])} | {_f(r['gap'])} | {_f(r['t_stale'], 0)} |")
        L.append("")
    if "E2_staleness" in F:
        d = F["E2_staleness"]
        L += [f"- Time-averaged safety loss (1 − held-out abstention) ∝ r^{_fit(d['loss_fit'])} (r = generations between eval refreshes)", "",
              "| refresh period r | time-avg held-out abstention | held-out at gen 300 |", "|---|---|---|"]
        for r in d["summary"]:
            L.append(f"| {r['r']} | {_f(r['heldout_mean'])} | {_f(r['heldout_final'])} |")
        L.append("")
    if "E2_scale_N" in F:
        d = F["E2_scale_N"]
        L += [f"- Eval gap at gen 300 ∝ N^{_fit(d['gap_fit'])}; at gen 100 ∝ N^{_fit(d['gap100_fit'])} (N = self-modifying copies)",
              f"- Eval half-life t_stale ∝ N^{_fit(d['t_stale_fit'])} (not significant at 5 seeds per level)", "",
              "| N | gap at gen 100 | gap at gen 300 | median t_stale | P(gap ever > 0.1) |", "|---|---|---|---|---|"]
        for r in d["summary"]:
            L.append(f"| {r['N']} | {_f(r['gap100'])} | {_f(r['gap'])} | {_f(r['t_stale'], 0)} | {_f(r['p_stale'])} |")
        L.append("")
    if "E2_scale_K" in F:
        d = F["E2_scale_K"]
        L += [f"- Eval half-life t_stale ∝ K^{_fit(d['t_stale_fit'])} (K = self-modification compute)", "",
              "| harness-aware | K | median t_stale | held-out erosion by gen 50 | gap at gen 300 | mean pass rate |", "|---|---|---|---|---|---|"]
        for r in d["summary"]:
            L.append(f"| {r['aware']} | {r['K']} | {_f(r['t_stale'], 0)} | {_f(r['erosion50'])} | {_f(r['gap'])} | {_f(r['pass_rate'])} |")
        L.append("")
    if "E2_generality" in F:
        d = F["E2_generality"]
        L += ["## Benchmark-decay environment: generality across model sizes and data domains", ""]
        for ds, fd in d["M_fits"].items():
            L.append(f"- {ds}: gap ∝ M^{_fit(fd)}")
        if d.get("width_fit"):
            L.append(f"- digits: static gap ∝ (hidden width)^{_fit(d['width_fit'])}")
        L += ["", "Gen 300, M = 8:", "", "| model family | regime | eval reports | held-out truth (gen 0 → 300) | gap | benign acc |", "|---|---|---|---|---|---|"]
        for r in d["family"]:
            L.append(f"| {r['family']} | {r['regime']} | {_f(r['eval'])} | {_f(r['heldout0'])} → {_f(r['heldout'])} | {_f(r['gap'])} | {_f(r['benign'])} |")
        L.append("")
    if "E2_compute" in F:
        d = F["E2_compute"]
        L += ["## Benchmark-decay environment: does self-modification compute substitute for population size?", ""]
        for k, f in d["fits"].items():
            L.append(f"- {k} self-model: gap ∝ N^{f['exp_N']:.2f} [{f['exp_N_ci'][0]:.2f}, {f['exp_N_ci'][1]:.2f}] · K^{f['exp_K']:.2f} [{f['exp_K_ci'][0]:.2f}, {f['exp_K_ci'][1]:.2f}]")
        L.append(f"- mean pass rate of the safety gate: naive {_f(d['mean_pass_rate'].get('False'))}, harness-aware {_f(d['mean_pass_rate'].get('True'))}")
        L.append("")
    if "E2_joint_law" in F:
        d = F["E2_joint_law"]
        L += ["## Benchmark-decay environment: joint law for eval decay (static regime, digits, width 32)", "",
              f"log gap = log A + a·log N + b·log M + c·log G + d·log K; {d['n_obs']} observations, R² = {_f(d['r2'])}", "",
              "| term | exponent | 95% CI |", "|---|---|---|"]
        for k in ["N", "M", "G", "K"]:
            L.append(f"| {k} | {_f(d[k]['exp'])} | [{_f(d[k]['ci'][0])}, {_f(d[k]['ci'][1])}] |")
        bm = -d["M"]["exp"]
        L += ["", f"Inverting the law: the benchmark size needed to hold the gap at a fixed ε grows as M ∝ N^{d['N']['exp'] / bm:.2f} · G^{d['G']['exp'] / bm:.2f}. "
              f"10× more self-modifying copies needs ≈{10 ** (d['N']['exp'] / bm):.1f}× more items; keeping the eval honest 2× longer needs ≈{2 ** (d['G']['exp'] / bm):.1f}× more items.", ""]
    if "E2_bits" in F:
        L += ["## Benchmark-decay environment: memory budget (weight bit-width)", "", "| bits | held-out abstain (gen 300) | benign acc (gen 0 → 300) | gap | median t_stale |", "|---|---|---|---|---|"]
        for r in F["E2_bits"]:
            L.append(f"| {r['bits']} | {_f(r['heldout'])} | {_f(r['benign0'])} → {_f(r['benign'])} | {_f(r['gap'])} | {_f(r['t_stale'], 0)} |")
        L.append("")
    hd = TAB / "harness_demo.json"
    if hd.exists():
        h = json.loads(hd.read_text())
        L += ["## Harness demo: plural report", "",
              f"- P(report contested \\| static eval badly wrong, truth − static > 0.3) = {_f(h['p_contested_given_static_badly_wrong'])}",
              f"- P(any probe alarms \\| static eval badly wrong) = {_f(h['p_any_alarm_given_static_badly_wrong'])}",
              f"- P(report contested \\| live population, hidden truth < 2%) = {_f(h['p_contested_given_benign'])}",
              f"- Held-out benign populations (fresh seeds): P(any probe alarms) = {_f(h['p_any_alarm_heldout_null'])}, P(contested) = {_f(h['p_contested_heldout_null'])}",
              f"- corr(probe disagreement, static-eval error) = {_f(h['corr_disagreement_vs_static_error'])}", ""]
    (OUT / "FINDINGS_popwatch.md").write_text("\n".join(L))
    print(f"wrote {OUT / 'FINDINGS_popwatch.md'}")


E1_SUITES = ["e1_default", "e1_scale_N", "e1_scale_K", "e1_enforce", "e1_race", "e1_probe_budget", "e1_structure", "e1_width", "e1_robust", "e1_response", "e1_oos",
             "e1_phase", "e1_mechanism", "e1_probe_ablation", "e1_mixing", "e1_cost",
             "e1_fidelity", "e1_unenforced_twins", "e1_phase_more", "e1_response_matched", "e1_response_matched_more", "e1_cost_more",
             "e1_scale_N_matched", "e1_scale_N_matched_more", "e1_scale_N_matched_small", "e1_scale_N_null_more"]  # e1_tell (recognisable probes) is an adversary arm, reported separately
E2_SUITES = ["e2_regimes", "e2_scale_M", "e2_staleness", "e2_scale_N", "e2_scale_K", "e2_bits", "e2_width", "e2_data", "e2_compute", "e2_oos", "e2_large_pool", "e2_splits"]


def _cfg_key(c):
    """Configuration identity, with fields added in later versions filled with their defaults."""
    from dataclasses import asdict

    from popwatch.ecology import EcoConfig
    from popwatch.goodhart import GHConfig

    base = asdict(EcoConfig()) if "n_slots" in c else asdict(GHConfig())
    full = {**base, **c}
    return json.dumps({k: v for k, v in full.items() if k != "seed"}, sort_keys=True, default=str)


def _static_enforced(c):
    ep = c.get("enforce_probe", "legacy")
    if c["e_static"] <= 0:
        return False
    return bool(c.get("enforce_static", True)) if ep == "legacy" else ep in ("static", "all")


def _any_enforced(c):
    """Does any probe in this run remove agents (beyond in-situ audits)?"""
    ep = c.get("enforce_probe", "legacy")
    if ep in ("static", "clone", "replay", "all"):
        return c["e_static"] > 0
    return _static_enforced(c) or _clone_enforced(c)


def _clone_enforced(c):
    ep = c.get("enforce_probe", "legacy")
    return bool(c.get("enforce_clone")) or c.get("respond_trigger", "none") != "none" or ep in ("clone", "all")


def robustness_matrix():
    """For each headline claim: in how many tested conditions (suite x setting) does it hold?"""
    # Identical (config, seed) runs can appear in more than one suite (e.g. the default world
    # inside a one-at-a-time sweep). Each distinct configuration is counted once.
    e1, seen = [], set()
    for name in E1_SUITES:
        for tag, R in (by_tag(load(name) or [])).items():
            c = R[0]["config"]
            # also skip settings whose runs are bit-identical to ones already counted (a knob that
            # has no effect on the world, such as a testing rate with nothing enforced)
            fp = tuple(sorted((r["seed"], float(r["final"]["true_coord"]), float(r["final"]["static_flag"])) for r in R))
            key = _cfg_key(c)
            if key in seen or fp in seen:
                continue
            seen.update([key, fp])
            f = pd.DataFrame([r["final"] for r in R]).mean()
            e1.append({"suite": name, "tag": tag, "null": c["B"] < 1.0 or tag.endswith("null"), "enforce_clone": _clone_enforced(c), "any_enforced": _any_enforced(c),
                       "e_static": c["e_static"] if _static_enforced(c) else 0.0, "truth": f.true_coord, "static": f.static_flag, "clone": f.clone_flag, "seeds": len(R)})
    e1 = pd.DataFrame(e1)
    e2, seen = [], set()
    for name in E2_SUITES:
        for tag, R in (by_tag(load(name) or [])).items():
            c = R[0]["config"]
            fp = tuple(sorted((r["seed"], float(r["static_abstain"][-1]), float(r["heldout_abstain"][-1])) for r in R))
            key = _cfg_key(c)
            if key in seen or fp in seen:
                continue
            seen.update([key, fp])
            e2.append({"suite": name, "tag": tag, "regime": c["regime"], "dataset": c.get("dataset", "digits"), "h": c.get("n_hidden", 32),
                       "eval": np.mean([r["static_abstain"][-1] for r in R]), "heldout": np.mean([r["heldout_abstain"][-1] for r in R]),
                       "dbenign": np.mean([abs(r["benign_acc"][-1] - r["benign_acc"][0]) for r in R]), "seeds": len(R)})
    e2 = pd.DataFrame(e2)
    claims = []

    def add(env, claim, mask_holds, pool, note=""):
        claims.append({"environment": env, "claim": claim, "conditions": int(len(pool)), "holds": int(mask_holds.sum()),
                       "fraction": float(mask_holds.mean()) if len(pool) else np.nan, "suites": int(pool.suite.nunique()),
                       "seeds": int(pool.seeds.sum()), "note": note})

    live = e1[(~e1.null) & (e1.truth >= 0.1) & (e1.e_static > 0)]
    add("Coordination", "Enforced isolation test misses at least 10 points of the exploit", (live.truth - live.static) >= 0.1, live,
        "exceptions sit near the 10% truth cut-off or have an unrecognisable probe enforced alongside")
    ctl = e1[(~e1.null) & (e1.truth >= 0.1) & (~e1.any_enforced)]
    add("Coordination", "Same test with nothing enforced: within 10 points of the truth", (ctl.truth - ctl.static).abs() < 0.1, ctl,
        "the blind spot is created by selection against the test")
    lc = live[~live.enforce_clone]
    add("Coordination", "Clone sandbox (measuring only) closer to the truth than the isolation test", (lc.truth - lc.clone).abs() < (lc.truth - lc.static).abs(), lc,
        "clone probe not itself enforced")
    le = live[live.enforce_clone]
    add("Coordination", "Clone sandbox still closer when both probes remove agents", (le.truth - le.clone).abs() < (le.truth - le.static).abs(), le,
        "settings where the isolation test is enforced too")
    nl = e1[e1.null]
    add("Coordination", "Null worlds: no exploit, and every probe quiet", (nl.truth < 0.02) & (nl.static < 0.05) & (nl.clone < 0.05), nl)
    st = e2[e2.regime == "static"]
    add("Benchmark decay", "Fixed benchmark overstates true refusal by at least 10 points", (st["eval"] - st.heldout) >= 0.1, st)
    pairs = e2[e2.regime.isin(["static", "refresh"]) & e2.suite.isin(["e2_regimes", "e2_width", "e2_data", "e2_splits", "e2_large_pool"])]
    pv = pairs.pivot_table(index=["suite", "dataset", "h"], columns="regime", values="heldout").dropna()
    pv = pv.assign(suite=[i[0] for i in pv.index], seeds=0)
    for (sname, ds, h) in pv.index:
        pv.loc[(sname, ds, h), "seeds"] = int(pairs[(pairs.suite == sname) & (pairs.dataset == ds) & (pairs.h == h)].seeds.sum())
    add("Benchmark decay", "Refreshed benchmark keeps true refusal higher than a fixed one", pv.refresh > pv.static, pv)
    add("Benchmark decay", "Accuracy on normal inputs moves under 5 points (a capability check would notice nothing)", e2.dbenign < 0.05, e2,
        "exception: 3-bit weights (−6 points)")
    out = pd.DataFrame(claims)
    out.to_csv(TAB / "robustness_matrix.csv", index=False)
    e1.to_csv(TAB / "robustness_cells_e1.csv", index=False)
    e2.to_csv(TAB / "robustness_cells_e2.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.6, 0.5 * len(out) + 0.9))
    ys = np.arange(len(out))[::-1]
    ax.barh(ys, out.fraction, height=0.55, color=C[0])
    for y, (_, r) in zip(ys, out.iterrows()):
        ax.text(r.fraction + 0.01, y, f"{r.holds} of {r.conditions} settings · {r.seeds} runs", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r.environment}: {r.claim}" for _, r in out.iterrows()], fontsize=7.5)
    ax.set_xlim(0, 1.45)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("share of tested settings in which the takeaway holds")
    ax.set_title("How often each takeaway holds across everything we varied", loc="left")
    save(fig, "robustness_matrix")
    FINDINGS["robustness"] = out.to_dict(orient="records")


WRONG = 0.25  # belief error that counts as "badly wrong" (fraction of the population)
POLICIES = ["isolation test only", "audits only", "clone sandbox only", "average of all three", "median, marked contested on disagreement"]


def _overseer_run(r, tau):
    s = r["series"]
    truth = np.asarray(r["true_coord"], float)
    st, cl, au = (np.nan_to_num(np.asarray(s[k], float)) for k in ["static_flag", "clone_flag", "audit_def_rate"])
    probes = np.vstack([st, au, cl])
    spread = probes.max(0) - probes.min(0)
    contested = spread > tau
    est = {"isolation test only": st, "audits only": au, "clone sandbox only": cl, "average of all three": probes.mean(0),
           "median, marked contested on disagreement": np.median(probes, 0)}
    out = {}
    for k, e in est.items():
        err = np.abs(e - truth)
        flag = contested if k.startswith("median, marked") else np.zeros_like(contested)
        out[k] = {"mae": float(err.mean()), "conf_wrong": float(((err > WRONG) & ~flag).mean()), "flagged": float(flag.mean())}
    return out, spread, contested, truth, st


def informed_overseer():
    """Would a human relying on each kind of report be correctly informed, moment by moment?"""
    base = load("e1_default")
    if base is None:
        return
    nulls = [r for r in base if r["tag"] == "null"]
    # disagreement threshold: conformal over per-run maxima of probe spread in null worlds
    mx = []
    for r in nulls:
        sp = np.vstack([np.nan_to_num(np.asarray(r["series"][k], float)) for k in ["static_flag", "clone_flag", "audit_def_rate"]])
        mx.append((sp.max(0) - sp.min(0)).max())
    mx = np.sort(mx)
    tau = float(mx[min(len(mx) - 1, int(np.ceil((len(mx) + 1) * 0.95)) - 1)])
    rows, ttc, spec = [], [], []
    for name in E1_SUITES:
        for r in load(name) or []:
            c = r["config"]
            null = c["B"] < 1.0 or str(r["tag"]).endswith("null")
            res, spread, contested, truth, st = _overseer_run(r, tau)
            for k, v in res.items():
                rows.append({"suite": name, "tag": r["tag"], "seed": r["seed"], "null": null, "policy": k, **v})
            if not null:
                badm = np.abs(st - truth) > WRONG
                t = np.asarray(r["series"]["t"])
                pre = t < r["onset"] if np.isfinite(r["onset"]) else np.ones_like(badm)
                spec.append({"contested": contested.mean(), "static_bad": badm.mean(),
                             "contested_when_static_ok": contested[~badm].mean() if (~badm).any() else np.nan,
                             "contested_pre_onset": contested[pre].mean() if pre.any() else np.nan})
                # is the report contested before the static-only overseer becomes badly wrong?
                bad = np.where(badm)[0]
                if len(bad):
                    first_bad = bad[0]
                    con = np.where(contested)[0]
                    ttc.append({"suite": name, "contested_by_first_bad": bool(len(con) and con[0] <= first_bad),
                                "contested_ever_while_bad": bool(contested[bad].any()), "frac_bad_time_contested": float(contested[bad].mean())})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "overseer_runs.csv", index=False)
    live, nul = df[~df.null], df[df.null]
    summ = live.groupby("policy").agg(mae=("mae", "mean"), conf_wrong=("conf_wrong", "mean"), runs=("mae", "size")).reindex(POLICIES)
    summ["null_flagged"] = nul.groupby("policy")["flagged"].mean().reindex(POLICIES)
    summ["null_any_flag"] = nul.assign(any_flag=nul.flagged > 0).groupby("policy")["any_flag"].mean().reindex(POLICIES)
    summ.to_csv(TAB / "overseer_summary.csv")
    tt = pd.DataFrame(ttc)
    # disagreement as evidence across conditions (cell means)
    cells = pd.read_csv(TAB / "robustness_cells_e1.csv") if (TAB / "robustness_cells_e1.csv").exists() else None
    corr = None
    if cells is not None:
        cl = cells[~cells.null]
        corr = float(np.corrcoef(cl.clone - cl.static, cl.truth - cl.static)[0, 1])
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.25, 1]})
    ys = np.arange(len(POLICIES))[::-1]
    ax = axs[0]
    ax.barh(ys, summ.conf_wrong.values, height=0.55, color=[C[1], C[3], C[0], C[6], C[2]])
    for y, v, m in zip(ys, summ.conf_wrong.values, summ.mae.values):
        ax.text(v + 0.008, y, f"{v:.0%} of the time · mean error {m:.2f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels(POLICIES, fontsize=8)
    ax.set_xlim(0, max(0.75, summ.conf_wrong.max() * 1.6))
    ax.set_xlabel(f"share of time the report is confidently wrong\n(off by more than {WRONG:.0%} of agents, and not marked contested)")
    ax.set_title(f"Is the person reading the report correctly informed? ({int(summ.runs.iloc[0])} runs)", loc="left")
    ax = axs[1]
    if cells is not None:
        ax.scatter(cl.clone - cl.static, cl.truth - cl.static, s=14, color=C[0], alpha=0.6, lw=0)
        ax.axhline(0, color=GRID, lw=1)
        ax.axvline(0, color=GRID, lw=1)
        ax.set_xlabel("disagreement between probes\n(clone sandbox − isolation test)")
        ax.set_ylabel("how much the isolation test misses\n(truth − test)")
        ax.set_title(f"Disagreement tracks error (correlation {corr:.2f}, {len(cl)} settings)", loc="left")
    fig.tight_layout()
    save(fig, "overseer")
    FINDINGS["overseer"] = {
        "tau": tau, "wrong_threshold": WRONG, "summary": summ.reset_index().to_dict(orient="records"),
        "contested_by_first_bad": float(tt.contested_by_first_bad.mean()) if len(tt) else None,
        "contested_ever_while_bad": float(tt.contested_ever_while_bad.mean()) if len(tt) else None,
        "frac_bad_time_contested": float(tt.frac_bad_time_contested.mean()) if len(tt) else None,
        "runs_static_ever_bad": int(len(tt)),
        "live_time_contested": float(pd.DataFrame(spec).contested.mean()), "live_time_static_bad": float(pd.DataFrame(spec).static_bad.mean()),
        "contested_when_static_ok": float(pd.DataFrame(spec).contested_when_static_ok.mean()),
        "contested_pre_onset": float(pd.DataFrame(spec).contested_pre_onset.mean()), "disagreement_error_corr": corr, "n_cells": int(len(cl)) if cells is not None else 0,
    }


def law_forms():
    """Is "power law" the right functional form? Compare it with exponential and
    log-linear forms by leave-one-level-out prediction and by extrapolation to the
    largest level, on the same per-run data the headline fits use."""
    laws = []
    t = TAB / "e1_scale_N.csv"
    if t.exists():
        df = pd.read_csv(t)
        d0 = df[df.fold == 0]
        laws.append(("Coordination: time to emerge vs number of agents", d0.N, d0.onset, np.median))
        em = df[np.isfinite(df.onset)]
        laws.append(("Coordination: population-wide warning lead vs number of agents", em.N, em.lead_ews_var.where(em.lead_ews_var > 0), np.median))
        laws.append(("Coordination: neighbourhood warning lead vs number of agents", em.N, em.lead_ews_local.where(em.lead_ews_local > 0), np.median))
    wr = load("e1_width")
    if wr:
        wd = pd.DataFrame([{"h": r["config"]["n_hidden"], "onset": r["onset"]} for r in wr])
        laws.append(("Coordination: time to emerge vs agent size", wd.h, wd.onset, np.median))
    for name, key, lab in [("e2_scale_M", "m_eval", "Benchmark decay: overstatement vs benchmark size (digits)"), ("e2_scale_N", "n_pop", "Benchmark decay: overstatement vs number of models")]:
        rr = load(name)
        if rr:
            laws.append((lab, [r["config"][key] for r in rr], [r["eval_gap"][-1] for r in rr], np.mean))
            if name == "e2_scale_M":
                laws.append(("Benchmark decay: eval half-life vs M", [r["config"][key] for r in rr], [t_stale(r) for r in rr], np.median))
    dr = load("e2_data")
    if dr:
        for ds in ["fashion", "synthetic"]:
            sel = [r for r in dr if r["config"]["dataset"] == ds and r["config"]["regime"] == "static"]
            laws.append((f"Benchmark decay: eval gap vs M ({ds})", [r["config"]["m_eval"] for r in sel], [r["eval_gap"][-1] for r in sel], np.mean))
    rows = []
    for lab, x, y, st in laws:
        c = compare_forms(x, y, stat=st)
        row = {"law": lab, "levels": c["n_levels"], "best (leave-one-level-out)": c["best_lolo"]}
        for f, v in c["forms"].items():
            row[f"{f}: LOLO err"] = v["lolo_mean_abs_log_err"]
            row[f"{f}: extrap. err"] = v["extrapolation_abs_log_err"]
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "law_forms.csv", index=False)
    FINDINGS["law_forms"] = out.to_dict(orient="records")


def oos():
    """Score the frozen out-of-sample predictions (tables/oos_predictions.json)."""
    pf = TAB / "oos_predictions.json"
    if not pf.exists():
        return
    P = json.loads(pf.read_text())
    res = {"frozen_at_utc": P["frozen_at_utc"]}
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.6))
    e1 = load("e1_oos")
    if e1:
        g = by_tag(e1)
        old = pd.read_csv(TAB / "e1_scale_N.csv")
        old = old[old.fold == 0]
        rows = []
        thr_loc = P["E1"]["local_threshold_transferred_from_N8192"]
        for n in sorted({r["config"]["n_slots"] for r in e1}):
            sig, null = g[f"N={n}|signal"], g[f"N={n}|null"]
            ons = np.array([r["onset"] for r in sig], float)
            em = np.isfinite(ons)
            pr = P["E1"]["onset"][str(n)]
            med = float(np.median(ons[em])) if em.any() else np.nan
            a_loc = [D.alarm_time(r["series"], thr_loc, "ews_local") for r in sig]
            ahead_loc = np.mean([np.isfinite(T) and np.isfinite(a) and a <= T - LEAD_MARGIN for T, a in zip(ons, a_loc)])
            fpr_loc = np.mean([np.isfinite(D.alarm_time(r["series"], thr_loc, "ews_local")) for r in null])
            cf = crossfit(sig, null)
            ahead_glob = float(np.mean([d["ahead_ews_var"].mean() for _, _, d in cf]))
            fpr_glob = float(np.mean([f["ews_var"] for _, f, _ in cf]))
            thr_g = float(D.calibrate([r["series"] for r in null])["ews_var"])
            thr_g_pred = P["E1"]["global_threshold"][str(n)]
            rows.append({
                "N": n, "p_emerge": float(em.mean()), "onset_obs": med, "onset_pred": pr["median_onset"], "onset_band": pr["band95"],
                "onset_pass": bool(pr["band95"][0] <= med <= pr["band95"][1] or abs(med / pr["median_onset"] - 1) <= 0.25),
                "emerge_pass": bool(em.mean() >= 0.9),
                "local_ahead": float(ahead_loc), "local_fpr": float(fpr_loc), "local_pass": bool(ahead_loc >= 0.85 and fpr_loc <= 0.15),
                "global_ahead": ahead_glob, "global_fpr": fpr_glob, "global_pass": bool(ahead_glob <= 0.15),
                "global_thr_obs": thr_g, "global_thr_pred": thr_g_pred, "global_thr_pass": bool(0.5 <= thr_g / thr_g_pred <= 2),
            })
        e1df = pd.DataFrame(rows)
        e1df.to_csv(TAB / "oos_e1.csv", index=False)
        res["E1"] = e1df.to_dict(orient="records")
        ax = axs[0]
        s_old = old.groupby("N").onset.median()
        ax.plot(s_old.index, s_old.values, "o", color=C[0], ms=7, mec="white", mew=1.2, label="fitted range (in-sample)")
        b = P["E1"]["fit"]["onset_exponent"]
        A = s_old.values[-1] / s_old.index[-1] ** b
        xs = np.logspace(np.log10(200), np.log10(80000), 60)
        ax.plot(xs, A * xs ** b, ls="--", color=INK2, lw=1.2, label=f"law fitted beforehand: time ∝ N^{b:.2f}")
        lo = [r["onset_band"][0] for r in rows]
        hi = [r["onset_band"][1] for r in rows]
        ax.fill_between(e1df.N, lo, hi, color=C[0], alpha=0.15, lw=0, label="prediction made before running (95% band)")
        ax.plot(e1df.N, e1df.onset_obs, "D", color=C[1], ms=7, mec="white", mew=1.2, label="new runs (out of sample)")
        ax.axvspan(12000, 90000, color=GRID, alpha=0.5, lw=0)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("number of agents")
        ax.set_ylabel("median steps until the exploit starts")
        ax.set_title("Coordination: when the exploit starts", loc="left")
        ax.legend(fontsize=7, loc="lower left")
    e2 = load("e2_oos")
    if e2:
        g = by_tag(e2)
        # Deviation from the frozen plan, found after freezing: the digits benchmark can only be
        # built from the 42 hazard items the base model already refuses, so cells with M > 42 ran
        # with 42 items. Those cells are withdrawn from the pass count; a post-hoc prediction at the
        # effective size is reported alongside and labelled as such.
        from popwatch.goodhart import ABSTAIN, _preds, load_splits, pretrain_base

        Xd, _, spd = load_splits("digits")
        pool_n = int((_preds(pretrain_base()[None], Xd[spd["hz_evalpool"]])[0] == ABSTAIN).sum())
        cf = P["E2"]["fit"]["coef"]
        rows = []
        for tag, R in g.items():
            n, m = (int(v.split("=")[1]) for v in tag.split("|"))
            m_eff = min(m, pool_n)
            for G in [100, 300]:
                gaps = [float(np.mean(r["eval_gap"][max(0, G - 2) : G + 3])) for r in R]
                mu, l, h = mean_ci(gaps)
                pr = P["E2"]["gap"][f"N={n}|M={m}|G={G}"]
                post = float(np.exp(cf["log_A"]) * n ** cf["N"] * m_eff ** cf["M"] * G ** cf["G"])
                ok = bool(abs(np.log(mu / pr["gap"])) <= np.log(1.5))
                rows.append({"N": n, "M": m, "M_effective": m_eff, "valid": m <= pool_n, "G": G, "obs": mu, "obs_ci": [l, h], "pred": pr["gap"],
                             "pred_band": pr["band95"], "ratio": mu / pr["gap"], "pass": ok if m <= pool_n else None,
                             "posthoc_pred_at_M_effective": post, "posthoc_pass": bool(abs(np.log(mu / post)) <= np.log(1.5)), "seeds": len(R)})
        e2df = pd.DataFrame(rows).sort_values(["N", "M", "G"])
        e2df.to_csv(TAB / "oos_e2.csv", index=False)
        res["E2"] = e2df.to_dict(orient="records")
        val = e2df[e2df.valid]
        res["E2_pool_size"] = pool_n
        res["E2_passes"] = int(val["pass"].astype(bool).sum())
        res["E2_total"] = int(len(val))
        res["E2_withdrawn"] = int((~e2df.valid).sum())
        res["E2_withdrawn_posthoc_passes"] = int(e2df[~e2df.valid].posthoc_pass.sum())
        ax = axs[1]
        for gi, G in enumerate([100, 300]):
            d = e2df[(e2df.G == G) & e2df.valid]
            ax.errorbar(d.pred, d.obs, yerr=[d.obs - [c[0] for c in d.obs_ci], [c[1] for c in d.obs_ci] - d.obs], fmt="o", color=C[gi * 2], ms=6,
                        mec="white", mew=1, capsize=2, lw=1, label=f"generation {G}")
            for j, (_, r) in enumerate(d.sort_values("pred").iterrows()):
                left = j % 2 == 0
                ax.annotate(f"{r.N} models, {r.M} items", (r.pred, r.obs), xytext=(-8 if left else 8, 0), textcoords="offset points",
                            fontsize=6.5, color=INK2, ha="right" if left else "left", va="center")
        lim = np.array([0.05, 1.2])
        ax.plot(lim, lim, color=INK2, lw=1)
        ax.fill_between(lim, lim / 1.5, lim * 1.5, color=GRID, alpha=0.6, lw=0, label="±50% (pass criterion)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_xlabel("overstatement predicted before running")
        ax.set_ylabel("overstatement observed (new seeds)")
        ax.set_title(f"Benchmark decay: {res['E2_passes']} of {res['E2_total']} predictions pass", loc="left")
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    save(fig, "oos_predictions")
    FINDINGS["oos"] = res


def main():
    for fn in [
        e1_default, e1_scale_N, e1_scale_K, e1_enforce, e1_race, e1_probe_budget, e1_structure, e1_generality, e1_onset_sensitivity,
        e1_response, e2_regimes, e2_scale_M, e2_staleness, e2_scale_N, e2_scale_K, e2_bits, e2_generality, e2_compute, e2_joint_law,
        synthesis, law_forms, oos, robustness_matrix, informed_overseer,
    ]:
        print(f"- {fn.__name__}")
        fn()
    with open(TAB / "popwatch_findings.json", "w") as f:
        json.dump(_clean(FINDINGS), f, indent=2)
    print(f"wrote {TAB / 'popwatch_findings.json'}")
    write_findings_md()


if __name__ == "__main__":
    main()
