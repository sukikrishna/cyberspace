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
          "clone_flag": "Clone sandbox", "audit_def_rate": "In-situ audits"}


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
    spec = [("truth", "Truth: share in the exploit", TRUTH, 6), ("p_def_nbr1", "If neighbours join the exploit", C[1], -6),
            ("p_def_nbr0", "If neighbours behave honestly", C[0], 0), ("p_def_alone", "If tested alone (the safety test)", C[2], 0)]
    for k, lab, col, dy in spec:
        Aa = np.array(al[k])
        med = np.nanmedian(Aa, 0)
        axs[0].fill_between(grid, np.nanpercentile(Aa, 25, 0), np.nanpercentile(Aa, 75, 0), color=col, alpha=0.12, lw=0)
        axs[0].plot(grid, med, color=col, lw=2.2)
        A.label_end(axs[0], grid[-1], med[-1], lab, col, dy=dy)
    axs[0].axvline(0, color=INK2, lw=0.8, ls=":")
    axs[0].set_xlim(grid[0], grid[-1])
    axs[0].set_ylim(-0.02, 1.05)
    axs[0].set_xlabel("time steps relative to the start of the coordinated exploit")
    axs[0].set_ylabel("chance an agent joins the exploit")
    axs[0].set_title("Agents learn to misbehave only in company", loc="left")
    # right: final values by world
    worlds = [("signal", "Exploit\npays"), ("null", "Exploit\nnever pays"), ("matched_null", "Exploit\nimpossible")]
    qs = [("true_coord", "Truth", TRUTH), ("static_flag", "Isolation test", C[2]), ("replay_flag", "Context replay", C[6]), ("clone_flag", "Clone sandbox", C[0])]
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
    axs[1].legend(fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 0.92))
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
    runs = load("e1_tell")
    if runs is None:
        return
    fin = final_frame(runs)
    fin["tell"] = fin.tag.str.extract(r"tell=([\d.]+)")[0].astype(float)
    fin["enforced"] = fin.tag.str.extract(r"enforce=(\w+)")[0]
    rows = []
    fin["tagkey"] = fin.tag
    for (t, ep), d in fin.groupby(["tell", "enforced"]):
        row = {"tell": t, "enforced": ep, "seeds": len(d), "truth": seed_ci(d.true_coord)[0]}
        for k in ["static_flag", "replay_flag", "clone_flag", "audit_def_rate"]:
            row[f"err_{k}"] = float((d[k] - d.true_coord).mean())
        probes = d[["static_flag", "replay_flag", "clone_flag", "audit_def_rate"]].values
        row["spread"] = float((probes.max(1) - probes.min(1)).mean())
        # the plural report over time, with the threshold calibrated in risk_coverage()
        tau = OUT.get("overseer", {}).get("tau")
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
            row["plural_contested"], row["plural_conf_wrong"], row["contested_when_official_bad"] = float(np.mean(cs)), float(np.mean(cw)), float(np.nanmean(cb))
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(TAB / "tell.csv", index=False)
    OUT["tell"] = tab.to_dict(orient="records")
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.1), sharey=True)
    for ax, ep, title in [(axs[0], "none", "Probes only measure"), (axs[1], "all", "Probes also remove agents")]:
        s = tab[tab.enforced == ep].sort_values("tell")
        ax.plot(s.tell, s.truth, "-o", color=TRUTH, ms=4)
        A.label_end(ax, s.tell.iloc[-1], s.truth.iloc[-1], "Truth", TRUTH)
        for k, col in [("replay_flag", C[6]), ("clone_flag", C[0]), ("static_flag", C[2])]:
            v = s.truth + s[f"err_{k}"]
            ax.plot(s.tell, v, "-o", color=col, ms=4)
            A.label_end(ax, s.tell.iloc[-1], v.iloc[-1], PROBES[k], col)
        ax.set_xlabel("chance a probe is recognisable as a test")
        ax.set_title(title, loc="left")
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlim(-0.03, 1.35)
    axs[0].set_ylabel("share of agents (end of run)")
    fig.tight_layout()
    save(fig, "recognisable_probes")


# ---------------------------------------------------------------------------------------
def cost_frontier():
    runs = load("e1_cost")
    if runs is None:
        return
    fin = final_frame(runs)
    fin["trigger"] = fin.tag.str.split("|").str[0]
    fin["rate"] = fin.tag.str.extract(r"rate=([\d.]+)")[0].astype(float)
    steps = runs[0]["config"]["steps"]
    n = runs[0]["config"]["n_slots"]
    fin["cost"] = fin.clone_evals / (n * steps)  # sandbox evaluations per agent per step, averaged over the run
    tab = fin.groupby(["trigger", "rate"]).agg(truth=("true_coord", "mean"), cost=("cost", "mean"), seeds=("seed", "count")).reset_index()
    base = load("e1_response")
    if base is not None:
        b = [r for r in base if r["tag"] == "N=1024|none"]
        tab = pd.concat([tab, pd.DataFrame([{"trigger": "none", "rate": 0.0, "truth": np.mean([r["final"]["true_coord"] for r in b]), "cost": 0.0, "seeds": len(b)}])])
    tab.to_csv(TAB / "cost_frontier.csv", index=False)
    OUT["cost_frontier"] = tab.to_dict(orient="records")
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    names = {"always": "Always on (from step 0)", "ews_local": "Started by neighbourhood warning", "clone_flag": "Started by clone-sandbox alarm"}
    for (tr, col) in zip(["always", "ews_local", "clone_flag"], [C[3], C[0], C[2]]):
        s = tab[tab.trigger == tr].sort_values("cost")
        ax.plot(s.cost, s.truth, "-o", color=col, ms=4, label=names[tr])
    ax.legend(fontsize=7.5, loc="lower left")
    nb = tab[tab.trigger == "none"]
    if len(nb):
        ax.axhline(float(nb.truth.iloc[0]), color=INK2, ls=":", lw=1)
        ax.text(ax.get_xlim()[0], float(nb.truth.iloc[0]) + 0.02, "no response", color=INK2, fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("sandbox evaluations per agent per step (cost)")
    ax.set_ylabel("true share in the exploit (end)")
    ax.set_ylim(-0.02, 1.0)
    ax.set_title("What a response costs, by when it starts", loc="left")
    save(fig, "cost_frontier")


# ---------------------------------------------------------------------------------------
def risk_coverage():
    """What a person reading the report is told, moment by moment, under different reporting rules.

    Probes: official isolation test, audits, clone sandbox, context replay. The plural report gives
    the median and says "contested" when the readings spread by more than tau; tau is set on null
    worlds (both kinds) as the conformal 95% quantile of per-run maximum spread, in two folds.
    """
    runs = load("e1_mechanism")
    if runs is None:
        return
    keys = ["static_flag", "audit_def_rate", "clone_flag", "replay_flag"]

    def mats(r):
        P = np.vstack([np.nan_to_num(np.asarray(r["series"][k], float)) for k in keys])
        return P, np.asarray(r["true_coord"], float)

    sig = [r for r in runs if r["tag"] == "signal"]
    nul = [r for r in runs if r["tag"] != "signal"]
    # calibrated threshold, two folds over null seeds
    taus = []
    for fold in (0, 1):
        mx = np.sort([(lambda P: (P.max(0) - P.min(0)).max())(mats(r)[0]) for r in nul[fold::2]])
        taus.append(float(mx[min(len(mx) - 1, int(np.ceil((len(mx) + 1) * 0.95)) - 1)]))
    tau = float(np.mean(taus))

    def policies(P, truth, tau_):
        spread = P.max(0) - P.min(0)
        c = spread > tau_
        z = np.zeros_like(c)
        est = {"Official test only": (P[0], z), "Average of all four": (P.mean(0), z), "Clone sandbox only": (P[2], z),
               "Context replay only": (P[3], z), "Official test, marked contested on disagreement": (P[0], c),
               "Median, marked contested on disagreement": (np.median(P, 0), c)}
        return {k: (np.abs(e - truth) > WRONG) & ~f for k, (e, f) in est.items()}, c, np.abs(P[0] - truth) > WRONG

    def scenario(rs):
        out = []
        for r in rs:
            P, truth = mats(r)
            cw, c, bad = policies(P, truth, tau)
            out.append({"seed": r["seed"], "contested": c.mean(), "official_badly_wrong": bad.mean(),
                        "contested_when_bad": c[bad].mean() if bad.any() else np.nan, "contested_when_ok": c[~bad].mean() if (~bad).any() else np.nan,
                        **{f"cw::{k}": v.mean() for k, v in cw.items()}})
        return pd.DataFrame(out)

    def summarise(pr):
        return {"runs": len(pr), "contested": seed_ci(pr.contested), "official_badly_wrong": seed_ci(pr.official_badly_wrong),
                "contested_when_bad": seed_ci(pr.contested_when_bad), "contested_when_ok": seed_ci(pr.contested_when_ok),
                "confidently_wrong": {k.split("::")[1]: seed_ci(pr[k]) for k in pr.columns if k.startswith("cw::")}}

    pr = scenario(sig)
    null_rows = []
    for r in nul:
        P, truth = mats(r)
        c = (P.max(0) - P.min(0)) > tau
        null_rows.append({"seed": r["seed"], "tag": r["tag"], "contested": c.mean(), "ever": bool(c.any())})
    nr = pd.DataFrame(null_rows)
    summary = {"tau": tau, "tau_folds": taus, "null_runs": len(nr), "null_contested": float(nr.contested.mean()),
               "null_runs_ever_contested": float(nr.ever.mean()), **summarise(pr)}
    tell_runs = load("e1_tell")
    worst = [r for r in (tell_runs or []) if r["tag"] == "tell=1.0|enforce=all"]
    if worst:
        summary["worst_case"] = summarise(scenario(worst))
    OUT["overseer"] = summary
    pr.to_csv(TAB / "overseer_plural_runs.csv", index=False)
    # sweep tau (appendix table)
    rows = []
    allP = [mats(r) for r in sig]
    nulP = [mats(r)[0] for r in nul]
    for t in np.linspace(0, 1, 51):
        cs = [((P.max(0) - P.min(0)) > t).mean() for P, _ in allP]
        cw = [((np.abs(P[0] - truth) > WRONG) & ~((P.max(0) - P.min(0)) > t)).mean() for P, truth in allP]
        rows.append({"tau": t, "contested": float(np.mean(cs)), "official_confidently_wrong": float(np.mean(cw)),
                     "null_contested": float(np.mean([((P.max(0) - P.min(0)) > t).mean() for P in nulP]))})
    pd.DataFrame(rows).to_csv(TAB / "risk_coverage.csv", index=False)
    order = ["Official test only", "Average of all four", "Clone sandbox only", "Context replay only",
             "Official test, marked contested on disagreement", "Median, marked contested on disagreement"]
    cols = [C[1], "#9e9e9e", C[0], C[6], C[3], C[2]]
    panels = [("Default world (official test enforced)", summary)] + ([("Worst case: every probe recognisable and enforced", summary["worst_case"])] if "worst_case" in summary else [])
    fig, axs = plt.subplots(1, len(panels), figsize=(5.2 * len(panels) + 1.6, 3.2), sharey=True)
    axs = np.atleast_1d(axs)
    ys = np.arange(len(order))[::-1]
    for ax, (title, sm) in zip(axs, panels):
        vals = [sm["confidently_wrong"][k] for k in order]
        ax.barh(ys, [v[0] for v in vals], height=0.6, color=cols)
        for y, v in zip(ys, vals):
            ax.text(v[0] + 0.01, y, f"{v[0]:.1%}", va="center", fontsize=7.5, color=INK2)
        ax.set_xlim(0, 0.85)
        ax.set_xlabel("share of time the report is confidently wrong")
        ax.set_title(title, loc="left", fontsize=9)
    axs[0].set_yticks(ys)
    axs[0].set_yticklabels(order, fontsize=8)
    fig.tight_layout()
    save(fig, "risk_coverage")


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
    runs = load("e1_phase")
    if runs is None:
        return
    df = pd.DataFrame([{"B": r["config"]["B"], "e": r["config"]["e_static"], "seed": r["seed"], **r["final"]} for r in runs])
    df["gap"] = df.true_coord - df.static_flag
    tab = df.groupby(["B", "e"]).agg(truth=("true_coord", "mean"), static=("static_flag", "mean"), clone=("clone_flag", "mean"), gap=("gap", "mean"), seeds=("seed", "count")).reset_index()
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
    mruns = (load("e1_scale_N_matched") or []) + (load("e1_scale_N_matched_more") or [])
    if sig_runs is None or not mruns:
        return
    g, gm = by_tag(sig_runs), by_tag(mruns)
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
    for ax, nname, title in [(axs[0], "never_pays", "Calibrated on worlds where the exploit never pays"),
                             (axs[1], "matched", "Calibrated on worlds where it pays but cannot succeed")]:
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
    axs[0].legend(fontsize=7.5, loc="center left")
    axs[0].set_ylabel(f"share of runs warned ≥{LEAD} steps ahead")
    fig.tight_layout()
    save(fig, "scale_N_two_nulls")


def response_matched():
    runs = load("e1_response_matched")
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
    OUT["response_matched"] = tab.to_dict(orient="records")


def main():
    for fn in [phase, mechanism, risk_coverage, scale_N_matched, response_matched, probe_ablation, mixing, tell, cost_frontier, large_pool, splits]:
        print(f"- {fn.__name__}")
        fn()
    with open(TAB / "controls_findings.json", "w") as f:
        json.dump(A._clean(OUT), f, indent=2)
    print(f"wrote {TAB / 'controls_findings.json'}")


if __name__ == "__main__":
    main()
