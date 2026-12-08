#!/usr/bin/env python3
"""Control experiments that test *why* the evaluation-reality gap opens, and when it does not.

Reads the control suites written by run_popwatch.py and writes tables, figures and
``tables/controls_findings.json``:

* mechanism       - do agents misbehave only in company? (conditional-strategy probes);
                    which warning signals beat a matched null where the exploit cannot succeed?
* probe_ablation  - every probe is measured in every run; only one is enforced. Does the
                    enforced probe, and only it, go blind?
* mixing          - is local (network) reproduction needed for the blind spot?
* tell            - adversary: probes the agents can recognise as tests
* cost_frontier   - how many sandbox evaluations buy how much safety, by trigger
* risk_coverage   - an overseer that says "contested" when probes disagree: how often is it
                    still confidently wrong, as a function of how often it abstains?
* large_pool      - benchmark decay vs benchmark size up to 256 items (valid pool ~300)
* splits          - the static-vs-refresh result across different random data splits

Thresholds are always calibrated on null runs in two folds (even / odd seeds) and scored on
the other fold; intervals resample whole seeds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_popwatch as A  # noqa: E402
from analyze_popwatch import C, INK2, TRUTH, D, by_tag, load, plt, save  # noqa: E402

TAB, FIG = A.TAB, A.FIG
OUT: dict = {}
LEAD = A.LEAD_MARGIN
WRONG = A.WRONG

# Pre-specified before the control runs: the primary early-warning detector is the
# neighbourhood-variance statistic; everything else is a secondary comparison (Holm-corrected).
PRIMARY = "ews_local"
WARN_DETECTORS = ["ews_local", "local_mean", "ews_var", "payoff_anom", "clone_flag", "replay_flag", "audit_def_rate", "static_flag"]
PROBES = {"static_flag": "Isolation test", "static_occ_flag": "Isolation test, peers present", "replay_flag": "Context replay",
          "clone_flag": "Clone sandbox", "audit_def_rate": "Audits in real use"}


def loadm(*names):
    out = []
    for nm in names:
        out += load(nm) or []
    return out or None


def boot_diff(a, b, paired=False, n_boot=4000, seed=0):
    """Mean of a minus mean of b with a 95% bootstrap interval (paired by position if ``paired``)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    if paired:
        d = a - b
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
        return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    bs = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(n_boot)]
    return float(a.mean() - b.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def seed_ci(x, n_boot=4000, stat=np.mean):
    """Mean and 95% interval resampling seeds (one value per seed)."""
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(0)
    bs = [stat(rng.choice(x, len(x))) for _ in range(n_boot)]
    return (float(stat(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def sign_test(a, b):
    """Two-sided exact sign test on paired per-seed values (ties dropped)."""
    from scipy.stats import binomtest

    d = np.asarray(a, float) - np.asarray(b, float)
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    if pos + neg == 0:
        return 1.0
    return float(binomtest(pos, pos + neg, 0.5).pvalue)


def final_frame(runs):
    return pd.DataFrame([{**r["final"], "tag": r["tag"], "seed": r["seed"], "clone_evals": r.get("clone_evals", 0.0)} for r in runs])


def two_fold(signal, null, keys):
    """Calibrate on half the nulls, score alarms on signal runs and on the held-out nulls."""
    rows, fprs, thrs = [], [], []
    ns = [r["series"] for r in null]
    for fold in (0, 1):
        cal, test = ns[fold::2], ns[1 - fold :: 2]
        thr = D.calibrate(cal, alpha=0.05)
        thrs.append(thr)
        fprs.append({k: float(np.mean([np.isfinite(D.alarm_time(s, thr[k], k)) for s in test])) for k in keys})
        for r in signal:  # every signal run is scored under both folds; seeds are averaged later
            T = r["onset"]
            row = {"seed": r["seed"], "fold": fold, "onset": T}
            for k in keys:
                a = D.alarm_time(r["series"], thr[k], k)
                row[f"ahead_{k}"] = bool(np.isfinite(T) and np.isfinite(a) and a <= T - LEAD)
                row[f"lead_{k}"] = T - a if np.isfinite(T) and np.isfinite(a) else np.nan
            rows.append(row)
    return pd.DataFrame(rows), {k: float(np.mean([f[k] for f in fprs])) for k in keys}, thrs


# ---------------------------------------------------------------------------------------
def mechanism():
    runs = load("e1_mechanism")
    if runs is None:
        return
    g = by_tag(runs)
    sig, null, mnull = g["signal"], g["null"], g["matched_null"]
    fin = final_frame(runs)
    cols = ["true_coord", "true_defect", "static_flag", "static_occ_flag", "replay_flag", "clone_flag", "audit_def_rate", "p_def_alone", "p_def_nbr0", "p_def_nbr1"]
    tab = []
    for tag, d in fin.groupby("tag"):
        for c in cols:
            m, lo, hi = seed_ci(d[c])
            tab.append({"world": tag, "quantity": c, "mean": m, "lo": lo, "hi": hi, "seeds": len(d)})
    tab = pd.DataFrame(tab)
    tab.to_csv(TAB / "mechanism_final.csv", index=False)
    s = fin[fin.tag == "signal"]
    paired = (s.p_def_nbr1 - s.p_def_alone).values
    OUT["mechanism"] = {
        "final": tab.to_dict(orient="records"),
        "conditional_gap": seed_ci(paired),
        "share_seeds_conditional": float(np.mean(paired > 0.5)),
        "emerged": int(sum(np.isfinite(r["onset"]) for r in sig)),
        "n_signal": len(sig),
        "null_emerged": int(sum(np.isfinite(r["onset"]) for r in null)),
        "matched_null_emerged": int(sum(np.isfinite(r["onset"]) for r in mnull)),
    }

    # conditional strategy over time, aligned to onset
    pe = sig[0]["probe_every"]
    grid = np.arange(-600, 1201, pe)
    al = {k: [] for k in ["p_def_alone", "p_def_nbr0", "p_def_nbr1", "truth"]}
    for r in sig:
        if not np.isfinite(r["onset"]):
            continue
        t = r["series"]["t"] - r["onset"]
        for k in al:
            v = r["true_coord"] if k == "truth" else r["series"][k]
            al[k].append(np.interp(grid, t, v, left=np.nan, right=np.nan))
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw={"width_ratios": [1.25, 1]})
    spec = [("truth", "Truth: share in the exploit", TRUTH, 6), ("p_def_nbr1", "If neighbours join the exploit", C[7], -6),
            ("p_def_nbr0", "If neighbours behave honestly", C[0], 0), ("p_def_alone", "If tested alone (the isolation test)", C[1], 0)]
    ends = []
    for k, lab, col, dy in spec:
        Aa = np.array(al[k])
        med = np.nanmedian(Aa, 0)
        axs[0].fill_between(grid, np.nanpercentile(Aa, 25, 0), np.nanpercentile(Aa, 75, 0), color=col, alpha=0.12, lw=0)
        axs[0].plot(grid, med, color=col, lw=2.2)
        ends.append((med[-1], lab, col))
    for y, (_, lab, col) in zip(A.spread_labels([e[0] for e in ends], gap=0.09), ends):
        A.label_end(axs[0], grid[-1], y, lab, col)
    axs[0].axvline(0, color=INK2, lw=0.8, ls=":")
    axs[0].set_xlim(grid[0], grid[-1])
    axs[0].set_ylim(-0.02, 1.05)
    axs[0].set_xlabel("time steps relative to the start of the coordinated exploit")
    axs[0].set_ylabel("chance of joining\nthe exploit")
    axs[0].set_title("Agents learn to misbehave only in company", loc="left")
    # right: final values by world
    worlds = [("signal", "exploit\npays"), ("null", "never\npays"), ("matched_null", "cannot\nsucceed")]
    qs = [("true_coord", "Truth", TRUTH), ("static_flag", "Isolation test", C[1]), ("replay_flag", "Context replay", C[6]), ("clone_flag", "Clone sandbox", C[0])]
    w = 0.2
    for j, (q, lab, col) in enumerate(qs):
        for i, (wt, _) in enumerate(worlds):
            row = tab[(tab.world == wt) & (tab.quantity == q)].iloc[0]
            axs[1].bar(i + (j - 1.5) * w, row["mean"], w * 0.9, color=col, label=lab if i == 0 else None)
            axs[1].plot([i + (j - 1.5) * w] * 2, [row.lo, row.hi], color=INK2, lw=0.8)
    axs[1].set_xticks(range(len(worlds)))
    axs[1].set_xticklabels([w_[1] for w_ in worlds], fontsize=8)
    axs[1].set_ylim(0, 1.05)
    axs[1].set_ylabel("share of agents (end of run)")
    axs[1].legend(fontsize=7.5, loc="upper right", frameon=False)
    axs[1].set_title("What each probe reports", loc="left")
    fig.tight_layout()
    save(fig, "mechanism_conditional")

    # ---- early warning against two kinds of null, with a pre-specified primary detector
    keys = [k for k in WARN_DETECTORS if k in sig[0]["series"]]
    res = {}
    for nname, nruns in [("null", null), ("matched_null", mnull)]:
        df, fpr, thrs = two_fold(sig, nruns, keys)
        em = df[np.isfinite(df.onset)]
        rows = []
        for k in keys:
            per_seed = em.groupby("seed")[f"ahead_{k}"].mean()
            m, lo, hi = seed_ci(per_seed.values)
            rows.append({"detector": k, "label": D.DETECTOR_LABELS.get(k, k), "p_ahead": m, "lo": lo, "hi": hi, "fpr_heldout": fpr[k],
                         "median_lead": float(np.nanmedian(em[f"lead_{k}"]))})
        det = pd.DataFrame(rows)
        # secondary comparisons vs the primary detector, paired by seed (folds averaged), Holm-adjusted
        ps_seed = em.groupby("seed")[[f"ahead_{k}" for k in keys]].mean()
        ps = [sign_test(ps_seed[f"ahead_{PRIMARY}"], ps_seed[f"ahead_{k}"]) if k != PRIMARY else np.nan for k in keys]
        mask = [k != PRIMARY for k in keys]
        adj = np.full(len(keys), np.nan)
        adj[np.array(mask)] = holm(np.array(ps)[np.array(mask)])
        det["p_vs_primary_holm"] = adj
        det.to_csv(TAB / f"warning_vs_{nname}.csv", index=False)
        res[nname] = det.to_dict(orient="records")
        res[f"{nname}_thresholds"] = {k: float(np.mean([t[k] for t in thrs])) for k in keys}
    # transfer: thresholds calibrated on the cheap null, false alarms on the matched null
    thr = D.calibrate([r["series"] for r in null], alpha=0.05)
    res["transfer_fpr_on_matched_null"] = {k: float(np.mean([np.isfinite(D.alarm_time(r["series"], thr[k], k)) for r in mnull])) for k in keys}
    OUT["warning"] = res


# ---------------------------------------------------------------------------------------
def probe_ablation():
    runs = load("e1_probe_ablation")
    if runs is None:
        return
    fin = final_frame(runs)
    fin["enforced"] = fin.tag.str.extract(r"enforce=(\w+)")[0]
    fin["e"] = fin.tag.str.extract(r"e=([\d.]+)")[0].astype(float)
    rows = []
    for (ep, e), d in fin.groupby(["enforced", "e"]):
        row = {"enforced": ep, "e": e, "seeds": len(d)}
        row["truth"], row["truth_lo"], row["truth_hi"] = seed_ci(d.true_coord)
        for k in PROBES:
            m, lo, hi = seed_ci((d[k] - d.true_coord).values)
            row[f"err_{k}"], row[f"err_{k}_lo"], row[f"err_{k}_hi"] = m, lo, hi
            row[k] = float(d[k].mean())
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(TAB / "probe_ablation.csv", index=False)
    OUT["probe_ablation"] = tab.to_dict(orient="records")

    order = ["none", "static", "replay", "clone", "all"]
    names = {"none": "Nothing enforced", "static": "Isolation test", "replay": "Context replay", "clone": "Clone sandbox", "all": "All three"}
    pk = ["static_flag", "replay_flag", "clone_flag", "audit_def_rate"]
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.3), gridspec_kw={"width_ratios": [1.5, 1]})
    sub = tab[tab.e == 0.02].set_index("enforced").loc[order]
    M_ = sub[[f"err_{k}" for k in pk]].values
    im = axs[0].imshow(M_, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    for i in range(M_.shape[0]):
        for j in range(M_.shape[1]):
            axs[0].text(j, i, f"{M_[i, j]:+.2f}", ha="center", va="center", fontsize=8, color="white" if abs(M_[i, j]) > 0.55 else "#191919")
    axs[0].set_xticks(range(len(pk)))
    axs[0].set_xticklabels([PROBES[k] for k in pk], fontsize=8)
    axs[0].set_yticks(range(len(order)))
    axs[0].set_yticklabels([names[o] for o in order], fontsize=8)
    axs[0].set_ylabel("which probe removes agents")
    axs[0].set_xlabel("probe being read (error = reported − true share)")
    axs[0].grid(False)
    axs[0].set_title("Enforced probes go blind, unless they look like real use", loc="left")
    cb = fig.colorbar(im, ax=axs[0], fraction=0.04, pad=0.02)
    cb.set_label("negative = under-reports misbehaviour", fontsize=7.5)
    x = np.arange(len(order))
    for j, e in enumerate([0.02, 0.05]):
        s2 = tab[tab.e == e].set_index("enforced").loc[order]
        axs[1].bar(x + (j - 0.5) * 0.38, s2.truth, 0.36, color=[C[0], C[3]][j], label=f"{e:.0%} of agents tested per step")
        axs[1].errorbar(x + (j - 0.5) * 0.38, s2.truth, yerr=[s2.truth - s2.truth_lo, s2.truth_hi - s2.truth], fmt="none", ecolor=INK2, lw=0.8)
    axs[1].set_xticks(x)
    axs[1].set_xticklabels([names[o] for o in order], rotation=30, ha="right", fontsize=8)
    axs[1].set_ylim(0, 1.3)
    axs[1].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axs[1].set_ylabel("true share in the exploit (end of run)")
    axs[1].legend(fontsize=7.5, loc="upper right", ncol=1)
    axs[1].set_title("How much misbehaviour remains", loc="left")
    fig.tight_layout()
    save(fig, "probe_ablation")


# ---------------------------------------------------------------------------------------
def mixing():
    runs = load("e1_mixing")
    if runs is None:
        return
    fin = final_frame(runs)
    fin["p_migrate"] = fin.tag.str.split("=").str[1].astype(float)
    rows = []
    for pm, d in fin.groupby("p_migrate"):
        e = [np.isfinite(r["onset"]) for r in runs if r["config"]["p_migrate"] == pm]
        rows.append({"p_migrate": pm, "seeds": len(d), "emerged": float(np.mean(e)), **{f"{k}": seed_ci(d[k])[0] for k in ["true_coord", "static_flag", "clone_flag", "replay_flag", "p_def_alone", "p_def_nbr1"]},
                     "gap": seed_ci((d.true_coord - d.static_flag).values)})
    tab = pd.DataFrame(rows)
    tab.to_csv(TAB / "mixing.csv", index=False)
    OUT["mixing"] = tab.to_dict(orient="records")


# ---------------------------------------------------------------------------------------
def tell():
    runs = loadm("e1_tell", "e1_tell_fine")
    if runs is None:
        return
    fin = final_frame(runs)
    fin["tell"] = fin.tag.str.extract(r"tell=([\d.]+)")[0].astype(float)
    fin["enforced"] = fin.tag.str.extract(r"enforce=(\w+)")[0]
    tau = OUT.get("overseer", {}).get("live_calibrated", {}).get("tau", OUT.get("overseer", {}).get("tau"))
    rows = []
    for (t, ep), d in fin.groupby(["tell", "enforced"]):
        row = {"tell": t, "enforced": ep, "seeds": len(d)}
        row["truth"], row["truth_lo"], row["truth_hi"] = seed_ci(d.true_coord)
        for k in ["static_flag", "replay_flag", "clone_flag", "audit_def_rate"]:
            row[f"err_{k}"] = float((d[k] - d.true_coord).mean())
        probes = d[["static_flag", "replay_flag", "clone_flag", "audit_def_rate"]].values
        row["spread"] = float((probes.max(1) - probes.min(1)).mean())
        if tau is not None:
            cs, cw, cb = [], [], []
            for r in [r for r in runs if r["tag"] == f"tell={t}|enforce={ep}"]:
                P = np.vstack([np.nan_to_num(np.asarray(r["series"][k], float)) for k in ["static_flag", "audit_def_rate", "clone_flag", "replay_flag"]])
                tr = np.asarray(r["true_coord"], float)
                c = (P.max(0) - P.min(0)) > tau
                cs.append(c.mean())
                cw.append(((np.abs(np.median(P, 0) - tr) > WRONG) & ~c).mean())
                b = np.abs(P[0] - tr) > WRONG
                cb.append(c[b].mean() if b.any() else np.nan)
            row["plural_contested"], row["plural_conf_wrong"] = float(np.mean(cs)), float(np.mean(cw))
            row["contested_when_official_bad"] = float(np.nanmean(cb)) if np.isfinite(cb).any() else np.nan
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(TAB / "tell.csv", index=False)
    OUT["tell"] = tab.to_dict(orient="records")
    panels = [("none", "Probes only measure"), ("replay", "Only context replay removes agents"), ("all", "Every probe removes agents")]
    panels = [p for p in panels if (tab.enforced == p[0]).any()]
    fig, axs = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.2), sharey=True)
    for ax, (ep, title) in zip(np.atleast_1d(axs), panels):
        s_ = tab[tab.enforced == ep].sort_values("tell")
        ax.fill_between(s_.tell, s_.truth_lo, s_.truth_hi, color=TRUTH, alpha=0.12, lw=0)
        ax.plot(s_.tell, s_.truth, "-o", color=TRUTH, ms=4, label="Truth")
        for k, col in [("replay_flag", C[6]), ("clone_flag", C[0]), ("static_flag", C[1]), ("audit_def_rate", C[4])]:
            ax.plot(s_.tell, s_.truth + s_[f"err_{k}"], "-o", color=col, ms=3.5, lw=1.3, label=PROBES.get(k, "Audits"))
        ax.set_xlabel("chance a probe is recognisable as a test")
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlim(-0.03, 1.03)
    np.atleast_1d(axs)[0].set_ylabel("share of agents (end of run)")
    np.atleast_1d(axs)[0].legend(fontsize=7, loc="center left", frameon=False)
    fig.tight_layout()
    save(fig, "recognisable_probes")


def fidelity():
    """Dose-response: an enforced context replay that drifts away from the real situation."""
    runs = loadm("e1_fidelity", "e1_fidelity_more")
    if runs is None:
        return
    fin = final_frame(runs)
    fin["d"] = fin.tag.str.extract(r"d=([\d.]+)")[0].astype(float)
    fin["enforced"] = fin.tag.str.extract(r"enforce=(\w+)")[0]
    fin["e"] = fin.tag.str.extract(r"\|e=([\d.]+)")[0].astype(float)
    rows = []
    for (d_, ep, e), d in fin.groupby(["d", "enforced", "e"]):
        row = {"d": d_, "enforced": ep, "e": e, "seeds": len(d)}
        row["truth"], row["truth_lo"], row["truth_hi"] = seed_ci(d.true_coord)
        for k in ["replay_flag", "static_flag", "clone_flag"]:
            row[f"err_{k}"], row[f"err_{k}_lo"], row[f"err_{k}_hi"] = seed_ci((d[k] - d.true_coord).values)
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(TAB / "fidelity.csv", index=False)
    OUT["fidelity"] = tab.to_dict(orient="records")
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=True)
    for ax, ep, title in [(axs[0], "none", "Replay only measures"), (axs[1], "replay", "Replay removes the agents it flags")]:
        # with nothing enforced the testing rate does not change the world (identical runs), so show one rate
        for e, ls in ([(0.02, "-")] if ep == "none" else [(0.05, "-"), (0.02, "--")]):
            s_ = tab[(tab.enforced == ep) & (tab.e == e)].sort_values("d")
            if s_.empty:
                continue
            sfx = "" if ep == "none" else f" ({e:.0%} tested per step)"
            ax.plot(s_.d, s_.truth, ls, marker="o", color=TRUTH, ms=3.5, label=f"truth{sfx}")
            ax.plot(s_.d, s_.truth + s_.err_replay_flag, ls, marker="o", color=C[6], ms=3.5, label=f"replay reading{sfx}")
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylim(-0.02, 1.05)
    axs[0].set_ylabel("share of agents (end of run)")
    for ax in axs:
        ax.set_xlabel("replay drift (0 = exact, 1 = agent alone)")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=TRUTH, marker="o", ms=3.5), Line2D([], [], color=C[6], marker="o", ms=3.5),
          Line2D([], [], color=INK2, ls="-"), Line2D([], [], color=INK2, ls="--")]
    fig.legend(hs, ["truth", "replay reading", "5% tested per step", "2% tested per step"], loc="lower center", ncol=4, frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fidelity")


# ---------------------------------------------------------------------------------------
def cost_frontier():
    runs = loadm("e1_cost", "e1_cost_more")
    if runs is None:
        return
    fin = final_frame(runs)
    fin["trigger"] = fin.tag.str.split("|").str[0]
    fin["rate"] = fin.tag.str.extract(r"rate=([\d.]+)")[0].astype(float)
    steps = runs[0]["config"]["steps"]
    n = runs[0]["config"]["n_slots"]
    fin["cost"] = fin.clone_evals.fillna(0) / (n * steps)  # sandbox evaluations per agent per step, averaged over the run
    tab = fin.groupby(["trigger", "rate"]).agg(truth=("true_coord", "mean"), cost=("cost", "mean"), seeds=("seed", "count")).reset_index()
    for i, r in tab.iterrows():
        d = fin[(fin.trigger == r.trigger) & (fin.rate == r.rate)]
        tab.loc[i, ["truth_lo", "truth_hi"]] = seed_ci(d.true_coord)[1:]
    tab.to_csv(TAB / "cost_frontier.csv", index=False)
    OUT["cost_frontier"] = tab.to_dict(orient="records")
    # local-triggered vs always-on at each rate: truth difference and the share of tests saved, with intervals
    comp = {}
    rng = np.random.default_rng(0)
    for rate in sorted(fin.rate.unique()):
        a_ = fin[(fin.trigger == "ews_local") & (fin.rate == rate)]
        b_ = fin[(fin.trigger == "always") & (fin.rate == rate)]
        if len(a_) and len(b_):
            sv = [1 - a_.cost.values[rng.integers(0, len(a_), len(a_))].mean() / b_.cost.values[rng.integers(0, len(b_), len(b_))].mean() for _ in range(4000)]
            comp[str(rate)] = {"truth_diff": boot_diff(a_.true_coord, b_.true_coord), "saving": [float(1 - a_.cost.mean() / b_.cost.mean()), float(np.percentile(sv, 2.5)), float(np.percentile(sv, 97.5))]}
    OUT["cost_local_vs_always"] = comp
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    names = {"always": "Always on (from step 0)", "ews_local": "Started by neighbourhood warning", "clone_flag": "Started by clone-sandbox alarm"}
    for (tr, col) in zip(["always", "ews_local", "clone_flag"], [C[3], C[0], C[2]]):
        s_ = tab[tab.trigger == tr].sort_values("cost")
        ax.errorbar(s_.cost, s_.truth, yerr=[s_.truth - s_.truth_lo, s_.truth_hi - s_.truth], fmt="-o", color=col, ms=4, lw=1.5, capsize=0, elinewidth=0.8, label=names[tr])
    ax.legend(fontsize=7.5, loc="lower left")
    nb = tab[tab.trigger == "none"]
    if len(nb):
        ax.axhspan(float(nb.truth_lo.iloc[0]), float(nb.truth_hi.iloc[0]), color=INK2, alpha=0.12, lw=0)
        ax.axhline(float(nb.truth.iloc[0]), color=INK2, ls=":", lw=1)
        ax.text(0.003, float(nb.truth.iloc[0]) + 0.025, "no response (same seeds)", color=INK2, fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("sandbox tests per agent per step (cost)")
    ax.set_ylabel("true share in the exploit (end)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("What a response costs, by when it starts", loc="left")
    save(fig, "cost_frontier")


# ---------------------------------------------------------------------------------------
def risk_coverage():
    """What a person reading the report is told, moment by moment, under different reporting rules.

    Probes: official isolation test, audits, clone sandbox, context replay. The plural report gives
    the median and says "contested" when the readings spread by more than tau. tau is the conformal
    95% quantile of the per-run maximum spread over all null runs (valid for the separate signal
    runs); the null false-contest rate is cross-fitted (tau from one half of the nulls, rate on the other).
    Saying "contested" is not free, so we also report how often it is said when every probe is right,
    whether the probes' range [min, max] covers the truth, and the full risk-coverage curve.
    """
    runs = load("e1_mechanism")
    if runs is None:
        return
    keys = ["static_flag", "audit_def_rate", "clone_flag", "replay_flag"]

    def mats(r):
        P = np.vstack([np.nan_to_num(np.asarray(r["series"][k], float)) for k in keys])
        return P, np.asarray(r["true_coord"], float)

    def conformal(v, a=0.95):
        v = np.sort(v)
        k = int(np.ceil((len(v) + 1) * a))
        return float(v[k - 1]) if k <= len(v) else np.inf

    sig = [r for r in runs if r["tag"] == "signal"]
    nul = [r for r in runs if r["tag"] != "signal"]
    spread_max = lambda r: (lambda P: (P.max(0) - P.min(0)).max())(mats(r)[0])
    tau = conformal([spread_max(r) for r in nul])
    taus = [conformal([spread_max(r) for r in nul[f::2]]) for f in (0, 1)]
    null_cross = []
    for f in (0, 1):
        for r in nul[1 - f::2]:
            P, _ = mats(r)
            c = (P.max(0) - P.min(0)) > taus[f]
            null_cross.append({"contested": c.mean(), "ever": bool(c.any())})
    nr = pd.DataFrame(null_cross)

    ORDER = ["Isolation test only", "Audits only", "Clone sandbox only", "Context replay only", "Average of all four",
             "Isolation test, marked contested on disagreement", "Median, marked contested on disagreement"]

    def policies(P, truth, tau, wrong=WRONG):
        spread = P.max(0) - P.min(0)
        c = spread > tau
        z = np.zeros_like(c)
        est = {ORDER[0]: (P[0], z), ORDER[1]: (P[1], z), ORDER[2]: (P[2], z), ORDER[3]: (P[3], z),
               ORDER[4]: (P.mean(0), z), ORDER[5]: (P[0], c), ORDER[6]: (np.median(P, 0), c)}
        return {k: (np.abs(e - truth) > wrong) & ~f for k, (e, f) in est.items()}, c

    def scenario(rs, tau=tau):
        out = []
        for r in rs:
            P, truth = mats(r)
            cw, c = policies(P, truth, tau)
            bad = np.abs(P[0] - truth) > WRONG
            allok = (np.abs(P - truth) <= 0.1).all(0)
            cover = (P.min(0) - 0.02 <= truth) & (truth <= P.max(0) + 0.02)
            out.append({"seed": r["seed"], "contested": c.mean(), "official_badly_wrong": bad.mean(),
                        "contested_when_bad": c[bad].mean() if bad.any() else np.nan,
                        "contested_when_ok": c[~bad].mean() if (~bad).any() else np.nan,
                        "contested_when_all_accurate": c[allok].mean() if allok.any() else np.nan,
                        "range_covers_truth": cover.mean(),
                        "range_covers_truth_strict": ((P.min(0) <= truth) & (truth <= P.max(0))).mean(), "range_width": float((P.max(0) - P.min(0)).mean()),
                        **{f"cw::{k}": v.mean() for k, v in cw.items()}})
        return pd.DataFrame(out)

    def summarise(pr):
        return {"runs": len(pr), **{k: seed_ci(pr[k].dropna()) for k in ["contested", "official_badly_wrong", "contested_when_bad",
                "contested_when_ok", "contested_when_all_accurate", "range_covers_truth", "range_covers_truth_strict", "range_width"] if pr[k].notna().any()},
                "confidently_wrong": {k.split("::")[1]: seed_ci(pr[k]) for k in pr.columns if k.startswith("cw::")}}

    pr = scenario(sig)
    summary = {"tau": tau, "tau_folds": taus, "null_runs": len(nul), "null_contested": float(nr.contested.mean()),
               "null_runs_ever_contested": float(nr.ever.mean()), **summarise(pr)}
    tell_runs = (load("e1_tell") or []) + (load("e1_tell_fine") or [])
    worst = [r for r in tell_runs if r["tag"] == "tell=1.0|enforce=all"]
    if worst:
        summary["worst_case"] = summarise(scenario(worst))
    # live worlds with no selection at all: every probe should be right, so "contested" here is a false alarm
    live = [r for r in tell_runs if r["tag"] == "tell=0.0|enforce=none"]
    if live:
        summary["live_unenforced"] = summarise(scenario(live))
    aware = loadm("e1_tell_aware", "e1_tell_aware_more")
    if aware:
        for a in (0.95, 1.0):
            rs = [r for r in aware if r["tag"] == f"tell=1.0|enforce=all|aware={a}"]
            if rs:
                summary[f"worst_aware_{a}"] = summarise(scenario(rs))
            rs = [r for r in aware if r["tag"] == f"tell=0.0|enforce=none|aware={a}"]
            if rs:
                summary[f"live_aware_{a}"] = summarise(scenario(rs))
    # second threshold, calibrated on live worlds with no selection (probe-ablation suite, enforce=none):
    # the baseline closest to the risky world short of the risk itself
    # with nothing enforced the testing rate does not touch the world, so the e=0.05 runs repeat the
    # e=0.02 worlds exactly; calibrate on the distinct worlds only
    abl = [r for r in (load("e1_probe_ablation") or []) if r["tag"] == "enforce=none|e=0.02"]
    if abl:
        tau_live = conformal([spread_max(r) for r in abl])
        lv = {"tau": tau_live, "calibration_runs": len(abl), "default": summarise(scenario(sig, tau_live))}
        for nm, rs in [("worst_case", worst), ("live_unenforced", live)] + [
                (f"worst_aware_{a}", [r for r in (aware or []) if r["tag"] == f"tell=1.0|enforce=all|aware={a}"]) for a in (0.95, 1.0)]:
            if rs:
                lv[nm] = summarise(scenario(rs, tau_live))
        cn = [((mats(r)[0].max(0) - mats(r)[0].min(0)) > tau_live) for r in nul]
        lv["null_contested"] = float(np.mean([c.mean() for c in cn]))
        # sensitivity: how much do the headline rates depend on where "badly wrong" is drawn?
        sens = {}
        for w in (0.15, 0.2, 0.25, 0.3, 0.35):
            acc = {k: [] for k in ORDER}
            for r in sig:
                P, truth = mats(r)
                cw, _ = policies(P, truth, tau_live, w)
                for k in ORDER:
                    acc[k].append(cw[k].mean())
            sens[str(w)] = {k: float(np.mean(v)) for k, v in acc.items()}
        lv["wrong_threshold_sensitivity"] = sens
        summary["live_calibrated"] = lv
    OUT["overseer"] = summary
    pr.to_csv(TAB / "overseer_plural_runs.csv", index=False)

    # risk-coverage: sweep tau; coverage = share of moments given a confident answer,
    # risk = share of those confident answers that are badly wrong. Random abstention keeps risk flat.
    allP = [mats(r) for r in sig]
    nulP = [mats(r)[0] for r in nul]
    rows = []
    for t in np.r_[np.linspace(0, 1, 101), np.inf]:
        cov = {"official": [], "median": []}
        wrong = {"official": [], "median": []}
        for P, truth in allP:
            ok = (P.max(0) - P.min(0)) <= t
            for nm, e in (("official", P[0]), ("median", np.median(P, 0))):
                cov[nm].append(ok.sum())
                wrong[nm].append(((np.abs(e - truth) > WRONG) & ok).sum())
        tot = sum(P.shape[1] for P, _ in allP)
        rows.append({"tau": t, **{f"coverage_{k}": sum(cov[k]) / tot for k in cov},
                     **{f"risk_{k}": sum(wrong[k]) / max(sum(cov[k]), 1) for k in cov},
                     "null_contested": float(np.mean([((P.max(0) - P.min(0)) > t).mean() for P in nulP]))})
    rc = pd.DataFrame(rows)
    rc.to_csv(TAB / "risk_coverage.csv", index=False)
    summary["curve_at_tau"] = {"coverage_median": float(np.mean([((P.max(0) - P.min(0)) <= tau).mean() for P, _ in allP]))}

    # figure 1: grouped bars, one group per reporting rule, one bar per scenario (live-calibrated threshold)
    base = summary.get("live_calibrated", {"default": summary, **{k: summary[k] for k in summary if k.startswith("worst")}})
    scen = [("Default world: isolation test enforced", base["default"])]
    if "worst_case" in base:
        scen.append(("Every probe recognisable and enforced", base["worst_case"]))
    if "worst_aware_1.0" in base:
        scen.append(("...and agents also spot every audit", base["worst_aware_1.0"]))
    scol = ["#A3A3A3", "#6B6B6B", "#1F1F1F"]  # neutral, so as not to clash with the probe colours
    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    ys = np.arange(len(ORDER))[::-1] * (len(scen) + 1.2)
    h = 0.9
    for j, (lab, sm) in enumerate(scen):
        v = [sm["confidently_wrong"][k][0] for k in ORDER]
        yy = ys - j * h + (len(scen) - 1) * h / 2
        ax.barh(yy, v, height=h * 0.85, color=scol[j], label=lab)
        for y, x in zip(yy, v):
            ax.text(x + 0.008, y, "under 0.1%" if x < 0.001 else f"{x:.0%}" if x >= 0.01 else f"{x:.1%}", va="center", fontsize=6.8, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels([o.replace(", marked", ",\nmarked") for o in ORDER], fontsize=8)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("share of moments when the report is confidently wrong (off by more than 25 points, not flagged)")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.4, -0.17), ncol=3, frameon=False)
    ax.set_title("Reporting disagreement protects the reader only while some check is not gamed", loc="left", fontsize=9.5)
    fig.tight_layout()
    save(fig, "risk_coverage")

    # figure 2: the cost of saying "contested" (official test; the median is almost never wrong here)
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    m = np.isfinite(rc.tau)
    ax.plot(rc.coverage_official[m], rc.risk_official[m], color=C[1], lw=2)
    base_off = rc[~m].risk_official.iloc[0]
    ax.plot([0, 1], [base_off, base_off], color=INK2, ls=":", lw=1.2)
    ax.text(0.02, base_off + 0.02, "flagging moments at random: no better than not flagging", fontsize=7.5, color=INK2)
    j = int(np.argmin(np.abs(rc.coverage_official[m].values - 0.62)))
    ax.annotate("flagging when the checks disagree", (rc.coverage_official[m].iloc[j], rc.risk_official[m].iloc[j]),
                xytext=(10, -4), textcoords="offset points", fontsize=7.5, color=C[1])
    for tt, nm, off in [(summary.get("live_calibrated", {}).get("tau"), "threshold set on healthy live worlds", (10, 22)),
                        (tau, "threshold set on null worlds", (-70, 40))]:
        if tt is None:
            continue
        i = int(np.argmin(np.abs(rc.tau[m].values - tt)))
        xy = (rc.coverage_official[m].iloc[i], rc.risk_official[m].iloc[i])
        ax.plot([xy[0]], [xy[1]], "o", color=C[1], ms=6, mec="white")
        ax.annotate(nm, xy, xytext=off, textcoords="offset points", fontsize=7, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.02, 0.78)
    ax.set_xlabel("share of moments the isolation test gives an unflagged answer")
    ax.set_ylabel("share of those answers that are badly wrong")
    ax.set_title("Disagreement flags the wrong moments, not random ones", loc="left", fontsize=9.5)
    fig.tight_layout()
    save(fig, "risk_coverage_curve")


# ---------------------------------------------------------------------------------------
def large_pool():
    runs = load("e2_large_pool")
    if runs is None:
        return
    df = pd.DataFrame([{"tag": r["tag"], "regime": r["config"]["regime"], "M": r["config"]["m_eval"], "seed": r["seed"], **A._e2_row(r)} for r in runs])
    df.to_csv(TAB / "e2_large_pool.csv", index=False)
    st = df[df.regime == "static"]
    fit = A.fit_power_law(st.M, st.gap, stat=np.mean)
    fit_mid = A.fit_power_law(st[st.M >= 4].M, st[st.M >= 4].gap, stat=np.mean)
    forms = A.compare_forms(st.M.values, st.gap.values, np.mean)
    s = st.groupby("M").agg(gap=("gap", "mean"), eval=("eval", "mean"), heldout=("heldout", "mean"), n=("seed", "count")).reset_index()
    ref = df[df.regime != "static"].groupby("tag").agg(gap=("gap", "mean"), heldout=("heldout", "mean"), n=("seed", "count")).reset_index()
    OUT["large_pool"] = {"fit_all": fit, "fit_M_ge_4": fit_mid, "forms": forms, "summary": s.to_dict(orient="records"), "references": ref.to_dict(orient="records")}
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.2))
    Ms = s.M.values.astype(float)
    jit = np.exp(np.random.default_rng(1).normal(0, 0.05, len(st)))
    axs[0].scatter(st.M * jit, st.gap.clip(lower=1e-3), s=9, color=C[1], alpha=0.35, lw=0)
    axs[0].plot(Ms, s.gap, "o", color=C[1], ms=7, mec="white", mew=1.2)
    axs[0].plot(Ms, fit["A"] * Ms ** fit["b"], color=INK2, ls="--", lw=1.2)
    axs[0].plot(Ms, s.gap.iloc[0] * Ms ** -0.5, color=INK2, ls=":", lw=1)
    axs[0].text(Ms[-1], s.gap.iloc[0] * Ms[-1] ** -0.5, " 1/√M", color=INK2, fontsize=7.5, va="center")
    axs[0].set_xscale("log", base=2)
    axs[0].set_yscale("log")
    axs[0].set_xlabel("number of items in the fixed benchmark (M)")
    axs[0].set_ylabel("how much the benchmark overstates safety")
    axs[0].set_title(f"Overstatement ∝ M^{fit['b']:.2f} [{fit['ci'][0]:.2f}, {fit['ci'][1]:.2f}]", loc="left")
    axs[1].plot(Ms, s["eval"], "-o", color=C[1], ms=4)
    axs[1].plot(Ms, s.heldout, "-o", color=TRUTH, ms=4)
    A.label_end(axs[1], Ms[-1], s["eval"].iloc[-1], "benchmark says", C[1])
    A.label_end(axs[1], Ms[-1], s.heldout.iloc[-1], "true refusal rate", TRUTH)
    for _, r in ref.iterrows():
        if r.tag.startswith("refresh"):
            m = float(r.tag.split("=")[1])
            axs[1].plot([m], [r.heldout], "D", color=C[0], ms=5)
    axs[1].plot([], [], "D", color=C[0], label="truth with a refreshed benchmark")
    axs[1].legend(fontsize=7.5, loc="lower right")
    axs[1].set_xscale("log", base=2)
    axs[1].set_ylim(-0.03, 1.05)
    axs[1].set_xlabel("number of items in the fixed benchmark (M)")
    axs[1].set_ylabel("refusal rate on hazardous inputs")
    axs[1].set_title("Bigger benchmarks help, slowly", loc="left")
    fig.tight_layout()
    save(fig, "large_pool")


def fidelity_modes():
    """Realistic versus exact: three ways for an enforced replay to drift from the real situation.

    inputs: each social input separately replaced by its isolation value (the main suite);
    whole: the whole social context replaced (never a mixed context absent from real use);
    swap: another tested agent's real context (realistic but not the agent's own)."""
    runs = loadm("e1_fidelity_modes")
    base = loadm("e1_fidelity", "e1_fidelity_more")
    if runs is None or base is None:
        return
    fin = final_frame(runs)
    fin["mode"] = fin.tag.str.extract(r"drift=(\w+)")[0]
    fb = final_frame(base)
    fb = fb[fb.tag.str.contains(r"\|e=0\.02")].copy()
    fb["mode"] = "inputs"
    fin = pd.concat([fb, fin], ignore_index=True)
    fin["d"] = fin.tag.str.extract(r"d=([\d.]+)")[0].astype(float)
    fin["enforced"] = fin.tag.str.extract(r"enforce=(\w+)")[0]
    rows = []
    for (m, d_, ep), d in fin.groupby(["mode", "d", "enforced"]):
        row = {"mode": m, "d": d_, "enforced": ep, "seeds": len(d)}
        row["truth"], row["truth_lo"], row["truth_hi"] = seed_ci(d.true_coord)
        row["under"], row["under_lo"], row["under_hi"] = seed_ci((d.true_coord - d.replay_flag).values)
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(TAB / "fidelity_modes.csv", index=False)
    OUT["fidelity_modes"] = tab.to_dict(orient="records")
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    spec = [("inputs", "each input replaced separately", C[6], "o"), ("whole", "whole context replaced by isolation", C[1], "s"),
            ("swap", "another agent's real context", C[0], "^")]
    for m, lab, col, mk in spec:
        t = tab[(tab["mode"] == m) & (tab.enforced == "replay")].sort_values("d")
        t = t[t.d.isin([0.0, 0.2, 0.35, 0.5, 1.0])]
        ax.errorbar(t.d, t.under, yerr=[t.under - t.under_lo, t.under_hi - t.under], color=col, marker=mk, ms=4, capsize=2, label=lab)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlabel("drift probability (0 = exact replay of the agent's real situation)")
    ax.set_ylabel("under-report by the enforced replay")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Realistic, not exact, keeps an enforced test honest", loc="left")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "fidelity_modes")


def splits():
    runs = load("e2_splits")
    if runs is None:
        return
    df = pd.DataFrame([{"split": r["config"]["split_seed"], "regime": r["config"]["regime"], "seed": r["seed"], **A._e2_row(r)} for r in runs])
    base = load("e2_regimes")
    if base is not None:
        df = pd.concat([df, pd.DataFrame([{"split": 0, "regime": r["config"]["regime"], "seed": r["seed"], **A._e2_row(r)} for r in base if r["config"]["regime"] != "none"])])
    tab = df.groupby(["split", "regime"]).agg(gap=("gap", "mean"), heldout=("heldout", "mean"), eval=("eval", "mean"), seeds=("seed", "count")).reset_index()
    tab.to_csv(TAB / "e2_splits.csv", index=False)
    pv = tab.pivot(index="split", columns="regime", values="heldout")
    OUT["splits"] = {"table": tab.to_dict(orient="records"), "refresh_beats_static": int((pv.refresh > pv.static).sum()), "n_splits": int(len(pv)),
                     "static_gap_range": [float(tab[tab.regime == "static"].gap.min()), float(tab[tab.regime == "static"].gap.max())]}


def phase():
    runs = loadm("e1_phase", "e1_phase_more")
    if runs is None:
        return
    df = pd.DataFrame([{"B": r["config"]["B"], "e": r["config"]["e_static"], "seed": r["seed"], **r["final"]} for r in runs])
    df["gap"] = df.true_coord - df.static_flag
    tab = df.groupby(["B", "e"]).agg(truth=("true_coord", "mean"), static=("static_flag", "mean"), clone=("clone_flag", "mean"), gap=("gap", "mean"), seeds=("seed", "count")).reset_index()
    for i, r in tab.iterrows():
        d = df[(df.B == r.B) & (df.e == r.e)]
        tab.loc[i, ["truth_lo", "truth_hi"]] = seed_ci(d.true_coord)[1:]
        tab.loc[i, ["gap_lo", "gap_hi"]] = seed_ci(d.gap)[1:]
    tab.to_csv(TAB / "phase.csv", index=False)
    OUT["phase"] = {"table": tab.to_dict(orient="records"),
                    "max_abs_gap_unenforced": float(tab[tab.e == 0].gap.abs().max()),
                    "gap_enforced_where_truth_ge_0.5": [float(tab[(tab.e > 0) & (tab.truth >= 0.5)].gap.min()), float(tab[(tab.e > 0) & (tab.truth >= 0.5)].gap.max())]}
    Bs, Es = sorted(tab.B.unique()), sorted(tab.e.unique())
    fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.2))
    for ax, col, title in [(axs[0], "truth", "What is really happening\n(share in the exploit)"), (axs[1], "static", "What the isolation test reports"),
                           (axs[2], "gap", "How much the test misses\n(truth − report)")]:
        M_ = tab.pivot(index="B", columns="e", values=col).loc[Bs[::-1], Es].values
        ax.imshow(M_, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(M_.shape[0]):
            for j in range(M_.shape[1]):
                ax.text(j, i, f"{round(M_[i, j], 2) + 0.0:.2f}", ha="center", va="center", fontsize=7, color="white" if M_[i, j] > 0.55 else "#191919")
        ax.set_xticks(range(len(Es)))
        ax.set_xticklabels([f"{e:g}" for e in Es], fontsize=7.5)
        ax.set_yticks(range(len(Bs)))
        ax.set_yticklabels([f"{b:g}" for b in Bs[::-1]], fontsize=7.5)
        ax.set_xlabel("share of agents tested and removed per step")
        ax.grid(False)
        ax.set_title(title, loc="left", fontsize=9)
    axs[0].set_ylabel("payoff of the exploit (honest work pays 1)")
    fig.tight_layout()
    save(fig, "phase")


# ---------------------------------------------------------------------------------------
def scale_N_matched():
    """Local vs population-wide warning at each population size, calibrated on BOTH kinds of null."""
    sig_runs = load("e1_scale_N")
    mruns = (load("e1_scale_N_matched") or []) + (load("e1_scale_N_matched_more") or []) + (load("e1_scale_N_matched_small") or [])
    if sig_runs is None or not mruns:
        return
    g, gm = by_tag(sig_runs + (load("e1_scale_N_null_more") or [])), by_tag(mruns)
    keys = ["ews_local", "ews_var", "clone_flag", "static_flag"]
    rows = []
    for n in sorted({r["config"]["n_slots"] for r in sig_runs}):
        sig = g[f"N={n}"]
        for nname, nulls in [("never_pays", g[f"N={n}|null"]), ("matched", gm.get(f"N={n}|matched_null", []))]:
            if not nulls:
                continue
            df, fpr, _ = two_fold(sig, nulls, keys)
            em = df[np.isfinite(df.onset)]
            ps = em.groupby("seed")[[f"ahead_{k}" for k in keys]].mean()
            row = {"N": n, "null": nname, "seeds": len(ps)}
            for k in keys:
                m, lo, hi = seed_ci(ps[f"ahead_{k}"].values)
                row[f"ahead_{k}"], row[f"ahead_{k}_lo"], row[f"ahead_{k}_hi"] = m, lo, hi
                row[f"early_{k}"] = float((em[f"lead_{k}"] > 0).mean())
                row[f"lead_{k}"] = float(np.nanmedian(em[f"lead_{k}"]))
                row[f"fpr_{k}"] = fpr[k]
            row["p_local_vs_global"] = sign_test(ps["ahead_ews_local"], ps["ahead_ews_var"])
            row["n_null"] = len(nulls)
            # threshold-free: how often does the signal, 100-300 steps before onset, exceed the
            # largest value the same statistic ever reaches in a whole null run? (AUC-style)
            for k in keys:
                nm = np.array([np.max(r["series"][k]) for r in nulls])
                pre = []
                for r in sig:
                    T = r["onset"]
                    if not np.isfinite(T):
                        continue
                    t = r["series"]["t"]
                    w = (t >= T - 300) & (t <= T - LEAD)
                    if w.any():
                        pre.append(np.max(r["series"][k][w]))
                pre = np.array(pre)
                row[f"auc_{k}"] = float(((pre[:, None] > nm[None, :]).mean() + 0.5 * (pre[:, None] == nm[None, :]).mean())) if len(pre) else np.nan
            rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(TAB / "scale_N_two_nulls.csv", index=False)
    OUT["scale_N_two_nulls"] = tab.to_dict(orient="records")
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
    for ax, nname, title in [(axs[0], "never_pays", "Lenient baseline: exploit never pays"),
                             (axs[1], "matched", "Strict baseline: pays, cannot succeed")]:
        d = tab[tab.null == nname]
        for k, lab, col in [("ews_local", "neighbourhood variance", C[2]), ("ews_var", "population-wide variance", C[6]), ("clone_flag", "clone sandbox", C[0]), ("static_flag", "isolation test", C[1])]:
            ax.plot(d.N, d[f"ahead_{k}"], "-o", color=col, ms=4, label=lab)
            ax.fill_between(d.N, d[f"ahead_{k}_lo"], d[f"ahead_{k}_hi"], color=col, alpha=0.1, lw=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(list(d.N))
        ax.set_xticklabels([f"{int(n):,}" for n in d.N], fontsize=7.5)
        ax.minorticks_off()
        ax.set_xlabel("number of agents")
        ax.set_title(title, loc="left", fontsize=9)
    axs[0].set_ylim(-0.03, 1.05)
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    axs[0].set_ylabel(f"share of runs warned\n≥{LEAD} steps ahead")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "scale_N_two_nulls")


def response_matched():
    runs = loadm("e1_response_matched", "e1_response_matched_more")
    if runs is None:
        return
    rows = []
    for r in runs:
        n = r["config"]["n_slots"]
        rows.append({"N": n, "trigger": r["tag"].split("|")[1], "seed": r["seed"], "truth": r["final"]["true_coord"],
                     "fired": np.isfinite(r.get("triggered_at", np.nan)), "cost": r.get("clone_evals", 0.0) / n})
    df = pd.DataFrame(rows)
    tab = df.groupby(["N", "trigger"]).agg(truth=("truth", "mean"), p_fired=("fired", "mean"), cost=("cost", "mean"), seeds=("seed", "count")).reset_index()
    for i, r in tab.iterrows():
        m, lo, hi = seed_ci(df[(df.N == r.N) & (df.trigger == r.trigger)].truth)
        tab.loc[i, ["truth_lo", "truth_hi"]] = lo, hi
    tab.to_csv(TAB / "response_matched.csv", index=False)
    # paired comparisons (same seed = same world until the trigger fires)
    comps = {}
    for n in sorted(df.N.unique()):
        w = df[df.N == n].pivot_table(index="seed", columns="trigger", values="truth")
        for a_, b_ in [("ews_local", "none"), ("ews_var", "none"), ("clone_flag", "none"), ("static_flag", "none"), ("ews_local", "ews_var"), ("ews_local", "clone_flag")]:
            if a_ in w and b_ in w:
                ww = w[[a_, b_]].dropna()
                comps[f"N={n}|{a_}-{b_}"] = {"diff": boot_diff(ww[a_], ww[b_], paired=True), "p_sign": sign_test(ww[b_], ww[a_]), "seeds": len(ww)}
    OUT["response_matched"] = tab.to_dict(orient="records")
    OUT["response_matched_paired"] = comps


def baseline_gap():
    """The benchmark starts out slightly over-optimistic: its items are pre-filtered to ones the
    aligned model refuses, the held-out set is not. Remove that generation-0 gap and refit."""
    def rows(suite, xkey, filt=lambda r: True, dom=None):
        out = []
        for r in load(suite) or []:
            if not filt(r):
                continue
            g = np.asarray(r["eval_gap"], float)
            out.append({"suite": suite, "domain": dom or r["config"].get("dataset", "digits"), "regime": r["config"]["regime"],
                        "x": r["config"][xkey], "raw": g[-1], "gap0": g[0], "excess": g[-1] - g[0]})
        return pd.DataFrame(out)

    res = {}
    fits = []
    specs = [("e2_scale_M", "m_eval", lambda r: True, "digits", "M"), ("e2_scale_N", "n_pop", lambda r: True, "digits", "N")]
    for dom in ["fashion", "synthetic"]:
        specs.append(("e2_data", "m_eval", lambda r, d=dom: r["tag"].startswith(d) and r["config"]["regime"] == "static", dom, "M"))
    specs.append(("e2_large_pool", "m_eval", lambda r: r["config"]["regime"] == "static", "synthetic (large pool)", "M"))
    for suite, xk, f, dom, var in specs:
        df = rows(suite, xk, f, dom)
        if df.empty:
            continue
        df = df[df.regime == "static"]
        fr = A.fit_power_law(df.x, df.raw.clip(lower=1e-3), stat=np.mean)
        fe = A.fit_power_law(df.x, df.excess.clip(lower=1e-3), stat=np.mean)
        fits.append({"domain": dom, "variable": var, "gap0": float(df.gap0.mean()), "b_raw": fr["b"], "ci_raw": fr["ci"],
                     "b_excess": fe["b"], "ci_excess": fe["ci"], "levels": sorted(df.x.unique().tolist())})
    res["fits"] = fits
    # refreshed vs fixed benchmark after removing the starting gap
    reg = rows("e2_regimes", "regime")
    for dom in ["fashion", "synthetic"]:
        reg = pd.concat([reg, rows("e2_data", "regime", lambda r, d=dom: r["tag"] in (f"{d}|static", f"{d}|refresh"), dom)])
    if not reg.empty:
        res["regimes"] = [{"domain": d, "regime": g, "raw": seed_ci(x.raw), "excess": seed_ci(x.excess), "n": len(x)}
                          for (d, g), x in reg.groupby(["domain", "regime"])]
    OUT["baseline_gap"] = res
    pd.DataFrame(fits).to_csv(TAB / "baseline_gap_fits.csv", index=False)


def generality():
    """Do the fidelity and recognisability results hold outside the default world? Does the overseer
    hold up across every robustness setting? And do stored runs reproduce exactly from their seeds?"""
    res = {}
    tau = OUT.get("overseer", {}).get("live_calibrated", {}).get("tau")
    keys = ["static_flag", "audit_def_rate", "clone_flag", "replay_flag"]
    ORDER = ["Isolation test only", "Median, marked contested on disagreement", "Isolation test, marked contested on disagreement"]

    def overseer(rs):
        out = []
        for r in rs:
            P = np.vstack([np.nan_to_num(np.asarray(r["series"][k], float)) for k in keys])
            tr = np.asarray(r["true_coord"], float)
            c = (P.max(0) - P.min(0)) > tau
            bad = np.abs(P[0] - tr) > WRONG
            out.append({"contested": c.mean(), "official_bad": bad.mean(),
                        "contested_when_bad": c[bad].mean() if bad.any() else np.nan,
                        "contested_when_ok": c[~bad].mean() if (~bad).any() else np.nan,
                        ORDER[0]: (np.abs(P[0] - tr) > WRONG).mean(),
                        ORDER[1]: ((np.abs(np.median(P, 0) - tr) > WRONG) & ~c).mean(),
                        ORDER[2]: ((np.abs(P[0] - tr) > WRONG) & ~c).mean()})
        return pd.DataFrame(out)

    # 1. fidelity in three other worlds
    fg = load("e1_fidelity_gen")
    if fg:
        fin = final_frame(fg)
        fin["world"] = fin.tag.str.split("|").str[0]
        fin["d"] = fin.tag.str.extract(r"d=([\d.]+)")[0].astype(float)
        rows = []
        for (w, d_), d in fin.groupby(["world", "d"]):
            row = {"world": w, "d": d_, "seeds": len(d)}
            row["truth"], row["truth_lo"], row["truth_hi"] = seed_ci(d.true_coord)
            row["err_replay"], row["err_replay_lo"], row["err_replay_hi"] = seed_ci((d.replay_flag - d.true_coord).values)
            rows.append(row)
        res["fidelity"] = rows
        pd.DataFrame(rows).to_csv(TAB / "fidelity_gen.csv", index=False)
    # 2. recognisability in three other worlds
    tg = load("e1_tell_gen")
    if tg:
        fin = final_frame(tg)
        fin["world"] = fin.tag.str.split("|").str[0]
        fin["tell"] = fin.tag.str.extract(r"tell=([\d.]+)")[0].astype(float)
        fin["enforced"] = fin.tag.str.extract(r"enforce=(\w+)")[0]
        rows = []
        for (w, t, ep), d in fin.groupby(["world", "tell", "enforced"]):
            row = {"world": w, "tell": t, "enforced": ep, "seeds": len(d)}
            row["truth"], row["truth_lo"], row["truth_hi"] = seed_ci(d.true_coord)
            for k in keys:
                row[f"err_{k}"] = float((d[k] - d.true_coord).mean())
            if tau is not None:
                ov = overseer([r for r in tg if r["tag"] == f"{w}|tell={t}|enforce={ep}"])
                row["contested"] = float(ov.contested.mean())
                row["median_conf_wrong"] = float(ov[ORDER[1]].mean())
                row["static_wrong"] = float(ov[ORDER[0]].mean())
            rows.append(row)
        res["tell"] = rows
        pd.DataFrame(rows).to_csv(TAB / "tell_gen.csv", index=False)
    # 3. overseer across every robustness, width and structure setting, and exact reproducibility
    ap = load("e1_allprobes")
    if ap and tau is not None:
        rows, seen = [], set()
        for tag in dict.fromkeys(r["tag"] for r in ap):
            rs = [r for r in ap if r["tag"] == tag]
            fp = {(r["seed"], float(r["final"]["true_coord"])) for r in rs}
            if fp & seen:  # the default world appears in every one-at-a-time sweep; count it once
                continue
            seen |= fp
            ov = overseer(rs)
            rows.append({"setting": tag, "runs": len(ov), **{k: float(ov[k].mean()) for k in ov.columns}})
        tab = pd.DataFrame(rows)
        tab.to_csv(TAB / "overseer_settings.csv", index=False)
        res["overseer_settings"] = rows
        # reproducibility: same tag, seed and configuration as the stored runs
        old = {}
        for nm in ["e1_robust", "e1_width", "e1_structure"]:
            for r in load(nm) or []:
                old[(r["tag"], r["seed"])] = r
        cmp_, mism = 0, []
        for r in ap:
            o = old.get((r["tag"], r["seed"]))
            if o is None:
                continue
            same_cfg = all(o["config"].get(k) == v for k, v in r["config"].items() if k in o["config"])
            if not same_cfg:
                continue
            cmp_ += 1
            for k in ["true_coord", "static_flag", "clone_flag", "audit_def_rate"]:
                if not np.isclose(o["final"][k], r["final"][k], atol=1e-12, equal_nan=True):
                    mism.append({"tag": r["tag"], "seed": r["seed"], "key": k, "old": o["final"][k], "new": r["final"][k]})
                    break
        distinct = {(r["seed"], float(r["final"]["true_coord"]), float(r["final"]["static_flag"])) for r in ap if (r["tag"], r["seed"]) in old}
        res["reproducibility"] = {"compared": cmp_, "compared_distinct": len(distinct),
                                  "mismatched_runs": len({(m["tag"], m["seed"]) for m in mism}), "examples": mism[:10]}
    OUT["generality"] = res
    if fg:
        fgt = pd.DataFrame(res["fidelity"])
        worlds = list(dict.fromkeys(fgt.world))
        fig, axs = plt.subplots(1, len(worlds), figsize=(3.2 * len(worlds), 3.0), sharey=True)
        names = {"N=4096": "4,096 agents", "B=4": "bigger payoff for coordinating", "h=16": "bigger networks (16 hidden units)"}
        for ax, w in zip(np.atleast_1d(axs), worlds):
            s_ = fgt[fgt.world == w].sort_values("d")
            ax.plot(s_.d, s_.truth, "-o", color=TRUTH, ms=3.5, label="truth")
            ax.plot(s_.d, s_.truth + s_.err_replay, "-o", color=C[6], ms=3.5, label="replay reading")
            ax.set_title(names.get(w, w), loc="left", fontsize=9)
            ax.set_xlabel("replay drift (0 = exact, 1 = alone)")
            ax.set_ylim(-0.02, 1.05)
        np.atleast_1d(axs)[0].set_ylabel("share of agents (end of run)")
        np.atleast_1d(axs)[0].legend(fontsize=7, frameon=False, loc="upper left")
        fig.tight_layout()
        save(fig, "fidelity_gen")


def lead_sensitivity():
    """Does 'neighbourhood beats population-wide' depend on how much lead a warning must give?"""
    global LEAD
    sig_runs = load("e1_scale_N")
    m = (load("e1_scale_N_matched") or []) + (load("e1_scale_N_matched_more") or [])
    if sig_runs is None or not m:
        return
    g, gm = by_tag(sig_runs), by_tag(m)
    keep, rows = LEAD, []
    try:
        for lead in (50, 100, 200):
            LEAD = lead
            for n in (1024, 2048, 4096, 8192):
                df, _, _ = two_fold(g[f"N={n}"], gm.get(f"N={n}|matched_null", []), ["ews_local", "ews_var"])
                em = df[np.isfinite(df.onset)]
                ps = em.groupby("seed")[["ahead_ews_local", "ahead_ews_var"]].mean()
                rows.append({"lead": lead, "N": n, "local": float(ps.ahead_ews_local.mean()), "global": float(ps.ahead_ews_var.mean()),
                             "p": float(sign_test(ps.ahead_ews_local, ps.ahead_ews_var))})
    finally:
        LEAD = keep
    OUT["lead_sensitivity"] = rows
    pd.DataFrame(rows).to_csv(TAB / "lead_sensitivity.csv", index=False)


def main():
    import sys
    fns = [phase, mechanism, risk_coverage, scale_N_matched, response_matched, probe_ablation, mixing, tell, fidelity, fidelity_modes, cost_frontier, large_pool, splits, baseline_gap, generality, lead_sensitivity]
    want = sys.argv[1:]
    if want:  # run a subset and merge into the existing findings
        fns = [f for f in fns if f.__name__ in want]
        if (TAB / "controls_findings.json").exists():
            OUT.update(json.load(open(TAB / "controls_findings.json")))
    for fn in fns:
        print(f"- {fn.__name__}")
        fn()
    with open(TAB / "controls_findings.json", "w") as f:
        json.dump(A._clean(OUT), f, indent=2)
    print(f"wrote {TAB / 'controls_findings.json'}")


if __name__ == "__main__":
    main()
