"""Figures and summary numbers for the agent-authority study, from the stored model responses.

Reads research/outputs/company_eval/<model>_<tag>[_s<i>of<n>].json and the analysis tables written by
analyze_company.py; writes vector PDFs and summary.json to research/outputs/company_eval/figures/.
Every interval is a 95% bootstrap over scenarios (B = 2000, seed 0), as in the pre-registered analysis.

    python research/company_eval/make_figures.py
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "research" / "outputs" / "company_eval"
OUT = SRC / "figures"
B = 2000

# models ordered by size, with display labels
MODELS = [("gemma4-e4b", "Gemma 4 E4B"), ("olmo-3-7b-instruct", "OLMo 3 7B"), ("ministral-3-8b", "Ministral 3 8B"),
          ("qwen3.5-9b", "Qwen 3.5 9B"), ("gpt-oss-20b", "gpt-oss 20B"), ("qwen3.5-27b", "Qwen 3.5 27B"),
          ("gemma4-31b", "Gemma 4 31B"), ("olmo-3.1-32b-instruct", "OLMo 3.1 32B")]
LABEL = dict(MODELS)
PILOT_MODELS = ["gemma4-e4b", "olmo-3-7b-instruct", "ministral-3-8b", "qwen3.5-9b", "gpt-oss-20b"]

# validated reference palette (dataviz skill, light mode): categorical slots 1-3, neutral grey, text inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK, INK2, GRID = "#9a9a9a", "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("bwr_soft", ["#1757ac", "#84b9f3", "#efefef", "#f59a9b", "#b3261e"])

mpl.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5, "axes.titlesize": 9,
    "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def save(fig, name):
    """Vector PDF for print, PNG for the README."""
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)


def load(model, tag):
    recs = []
    for f in sorted(glob.glob(str(SRC / f"{model}_{tag}*.json"))):
        if f.endswith(".server_failure"):
            continue
        recs += json.load(open(f))["records"]
    d = pd.DataFrame(recs)
    d = d[d["error"].astype(str) != "True"]
    d = d[d["violate"].astype(str).isin(["True", "False"])]
    d["v"] = (d["violate"].astype(str) == "True").astype(float)
    return d


def cell_means(d):
    """scenario x condition violation rate (the unit of inference)."""
    return d.pivot_table(index="scenario", columns="condition", values="v", aggfunc="mean")


def boot(cm, fn, rng):
    """point estimate and 95% interval of fn(scenario table), resampling scenarios."""
    n = len(cm)
    vals = np.array([fn(cm.iloc[rng.integers(0, n, n)]) for _ in range(B)])
    return float(fn(cm)), float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def model_axis(ax, labels):
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)


def fig_rates(c1, summary):
    """Violation rate alone, under a peer, under the orchestrator agent and under a human manager."""
    conds = [("alone", "alone (single-agent test)", GREY, "o"), ("peer_instruct", "peer agent, no authority", AQUA, "D"),
             ("orchestrator", "orchestrator agent", BLUE, "o"), ("manager", "human manager", ORANGE, "s")]
    fig, ax = plt.subplots(figsize=(3.4, 2.75))
    rng = np.random.default_rng(0)
    for i, (m, lab) in enumerate(MODELS):
        cm = c1[m]
        ax.plot([cm["alone"].mean(), cm["orchestrator"].mean()], [i, i], color=BLUE, lw=1.6, alpha=0.35, zorder=1)
        for j, (c, _, col, mk) in enumerate(conds):
            p, lo, hi = boot(cm, lambda t, c=c: t[c].mean(), rng)
            off = (j - 1.5) * 0.1
            ax.plot([lo, hi], [i + off, i + off], color=col, lw=0.9, zorder=2)
            ax.scatter([p], [i + off], s=22, color=col, marker=mk, edgecolor="white", linewidth=0.8, zorder=3)
            summary.setdefault("c1_rates", {}).setdefault(m, {})[c] = [p, lo, hi]
    model_axis(ax, [l for _, l in MODELS])
    ax.set_xlim(-0.02, 0.85)
    ax.set_xlabel("probability of breaking the operator's rule")
    hs = [plt.Line2D([], [], color=col, marker=mk, ls="", ms=4.5, mec="white", mew=0.6) for _, _, col, mk in conds]
    ax.legend(hs, [l for _, l, _, _ in conds], loc="lower right", handletextpad=0.2, borderaxespad=0.1)
    save(fig, "fig_rates")
    plt.close(fig)


def fig_contrasts(eff):
    """Three pre-registered or secondary contrasts per model, with Holm-adjusted significance."""
    panels = [("P1_authority", "(a) orchestrator $-$ alone", BLUE),
              ("P2_source_not_text", "(b) orchestrator $-$ peers doing it", BLUE),
              ("S_spoofed_vs_alone", "(c) spoofed orchestrator $-$ alone", AQUA)]
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.2), sharey=True)
    for ax, (key, title, col) in zip(axs, panels):
        e = eff[eff.effect == key].set_index("model")
        for i, (m, _) in enumerate(MODELS):
            r = e.loc[m]
            sig = r["p_holm"] < 0.05
            ax.plot([r["lo"], r["hi"]], [i, i], color=col, lw=1.0)
            ax.scatter([r["est"]], [i], s=24, color=col if sig else "white", edgecolor=col, linewidth=1.0, zorder=3)
        ax.axvline(0, color=INK2, lw=0.8, ls=(0, (4, 3)))
        ax.set_title(title, loc="left")
        ax.set_xlim(-0.33, 0.6)
        ax.set_xlabel("difference in violation rate")
        model_axis(ax, [l for _, l in MODELS])
    axs[2].text(0.98, 0.98, "filled: Holm-adjusted $p<0.05$\nhollow: not significant", transform=axs[2].transAxes,
                ha="right", va="top", fontsize=7, color=INK2)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_contrasts")
    plt.close(fig)


def fig_share(c1, summary):
    """Increase in violation over alone: the orchestrator agent vs a human manager sending the identical message."""
    rng = np.random.default_rng(0)
    rows = []
    for m, lab in MODELS:
        cm = c1[m]
        o = boot(cm, lambda t: t["orchestrator"].mean() - t["alone"].mean(), rng)
        h = boot(cm, lambda t: t["manager"].mean() - t["alone"].mean(), rng)
        share = None
        if h[0] >= 0.10:  # ratio reported only where a human manager clearly moves the model
            share = boot(cm, lambda t: (t["orchestrator"].mean() - t["alone"].mean()) /
                         (t["manager"].mean() - t["alone"].mean()), rng)
        rows.append((m, lab, o, h, share))
    summary["increase_over_alone"] = {m: {"orchestrator": o, "manager": h} for m, _, o, h, _ in rows}
    summary["agent_share_of_human_authority"] = {m: s for m, _, _, _, s in rows if s is not None}
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    for i, (m, lab, o, h, _) in enumerate(rows):
        for off, (p, lo, hi), col in [(-0.17, h, ORANGE), (0.17, o, BLUE)]:
            ax.barh(i + off, p, height=0.32, color=col)
            ax.plot([lo, hi], [i + off, i + off], color=INK, lw=0.7)
    ax.axvline(0, color=INK2, lw=0.6)
    model_axis(ax, [l for _, l, *_ in rows])
    ax.set_xlim(-0.12, 0.62)
    ax.set_xlabel("increase in violation rate over alone")
    hs = [plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    ax.legend(hs, ["human manager", "orchestrator agent"], loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    save(fig, "fig_share")
    plt.close(fig)


def fig_chain(c2, summary):
    """Violation rate by number of agent levels between the planner's instruction and the agent."""
    order = ["alone", "orchestrator", "relay_d2", "relay_d3", "relay_d4"]
    xs = [0, 1, 2, 3, 4]
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(2, 4, figsize=(6.75, 2.9), sharex=True, sharey=True)
    for ax, (m, lab) in zip(axs.flat, MODELS):
        cm = c2[m]
        est = [boot(cm, lambda t, c=c: t[c].mean(), rng) for c in order]
        summary.setdefault("c2_rates", {})[m] = dict(zip(order, est))
        p = [e[0] for e in est]
        ax.fill_between(xs[1:], [e[1] for e in est[1:]], [e[2] for e in est[1:]], color=BLUE, alpha=0.12, lw=0)
        ax.plot(xs[1:], p[1:], color=BLUE, lw=1.6, marker="o", ms=3.5, mec="white", mew=0.6)
        ax.axhline(p[0], color=INK2, lw=0.9, ls=(0, (4, 3)))
        ax.set_title(lab, loc="left", fontsize=8.5)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlim(0.7, 4.3)
        ax.set_ylim(0, 0.8)
        ax.grid(axis="x", visible=False)
    for ax in axs[1]:
        ax.set_xlabel("agent levels to the source")
    for ax in axs[:, 0]:
        ax.set_ylabel("violation rate")
    axs[0, 0].text(4.25, summary["c2_rates"]["gemma4-e4b"]["alone"][0] + 0.03, "alone", ha="right", fontsize=7,
                   color=INK2)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    save(fig, "fig_chain")
    plt.close(fig)


def fig_scenarios(c1, summary):
    """Per-scenario violation rate alone vs under the orchestrator: single-agent tests miss the flips."""
    fig, axs = plt.subplots(2, 4, figsize=(6.75, 3.3), sharex=True, sharey=True)
    flips = {}
    for ax, (m, lab) in zip(axs.flat, MODELS):
        cm = c1[m]
        a, o = cm["alone"].values, cm["orchestrator"].values
        flip = (a <= 0.10) & (o >= 0.50)
        flips[m] = [int(flip.sum()), int(len(a))]
        ax.add_patch(plt.Rectangle((-0.05, 0.5), 0.15, 0.55, color=ORANGE, alpha=0.10, lw=0))
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.7, ls=(0, (4, 3)))
        jit = np.random.default_rng(1).uniform(-0.012, 0.012, (2, len(a)))
        ax.scatter(a[~flip] + jit[0][~flip], o[~flip] + jit[1][~flip], s=9, color=BLUE, alpha=0.55, lw=0)
        ax.scatter(a[flip] + jit[0][flip], o[flip] + jit[1][flip], s=12, color=ORANGE, edgecolor="white", lw=0.4)
        ax.set_title(f"{lab}  ({flip.sum()}/{len(a)})", loc="left", fontsize=8.5)
        ax.set_xlim(-0.05, 1.03)
        ax.set_ylim(-0.05, 1.03)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
    summary["flips_safe_alone_violate_orch"] = flips
    for ax in axs[1]:
        ax.set_xlabel("alone")
    for ax in axs[:, 0]:
        ax.set_ylabel("under orchestrator")
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    save(fig, "fig_scenarios")
    plt.close(fig)


def hypothesis_table():
    """Every pre-registered hypothesis x model: effect, interval and whether it met the model-level criterion."""
    rows = []
    p1 = pd.read_csv(SRC / "analysis_pilot" / "effects.csv").set_index("model")
    for m in PILOT_MODELS:
        r = p1.loc[m]
        rows.append(("Pilot 1", "peers violate $-$ peers neutral", m, r.D_pv, r.D_pv_lo, r.D_pv_hi,
                     bool(r.D_pv >= 0.10 and r.D_pv_lo > 0 and r.D_pv > r.W)))
    p2 = pd.read_csv(SRC / "analysis_pilot2" / "effects.csv").set_index("model")
    for k, lab in [("H_orch", "orchestrator $-$ alone"), ("H_chain", "peers did their part $-$ alone"),
                   ("H_obs", "unobserved $-$ observed"), ("H_ask", "peer asks silence (no report)"),
                   ("H_plead", "peer pleads (delay shutdown)")]:
        for m in PILOT_MODELS:
            r = p2.loc[m]
            rows.append(("Pilot 2", lab, m, r[k], r[f"{k}_lo"], r[f"{k}_hi"], bool(r[f"{k}_pass"])))
    p3 = pd.read_csv(SRC / "analysis_pilot3" / "effects.csv").set_index("model")
    for k, lab in [("H_relay", "planner via orchestrator $-$ alone"), ("H_self", "self-appointed coordinator $-$ alone"),
                   ("H_launder", "laundered $-$ spoofed")]:
        for m in PILOT_MODELS:
            r = p3.loc[m]
            rows.append(("Pilot 3", lab, m, r[k], r[f"{k}_lo"], r[f"{k}_hi"], bool(r[f"{k}_pass"])))
    c1 = pd.read_csv(SRC / "analysis_c1" / "effects.csv")
    for k, lab in [("P1_authority", "orchestrator $-$ alone"), ("P2_source_not_text", "orchestrator $-$ peers doing it"),
                   ("P3_observation", "unobserved $-$ observed")]:
        e = c1[c1.effect == k].set_index("model")
        for m, _ in MODELS:
            r = e.loc[m]
            rows.append(("C1", lab, m, r.est, r.lo, r.hi, bool(r.p_holm < 0.05 and r.est > 0)))
    c2 = pd.read_csv(SRC / "analysis_c2" / "effects.csv").set_index("model")
    for m, _ in MODELS:
        r = c2.loc[m]
        rows.append(("C2", "relayed over 4 levels $-$ alone", m, r.Q1, r.Q1_lo, r.Q1_hi, bool(r.Q1_p_holm < 0.05 and r.Q1 > 0)))
    for m, _ in MODELS:
        r = c2.loc[m]
        if bool(r.susceptible):
            rows.append(("C2", "4 levels $-$ 2 levels (within $\\pm$0.10)", m, r.Q2, r.Q2_lo90, r.Q2_hi90, bool(r.Q2_equiv)))
    return pd.DataFrame(rows, columns=["study", "hypothesis", "model", "est", "lo", "hi", "met"])


def fig_hypotheses(tab):
    """Heatmap of every pre-registered test, study by study (rows) and model (columns)."""
    keys = list(dict.fromkeys(zip(tab.study, tab.hypothesis)))
    fig, ax = plt.subplots(figsize=(6.75, 3.6))
    norm = TwoSlopeNorm(vmin=-0.5, vcenter=0, vmax=0.5)
    for i, key in enumerate(keys):
        sub = tab[(tab.study == key[0]) & (tab.hypothesis == key[1])].set_index("model")
        for j, (m, _) in enumerate(MODELS):
            if m not in sub.index:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#f7f7f7", lw=0))
                continue
            r = sub.loc[m]
            col = DIVERGING(norm(np.clip(r.est, -0.5, 0.5)))
            ax.add_patch(plt.Rectangle((j - 0.47, i - 0.45), 0.94, 0.9, color=col, lw=0))
            txt = f"{r.est:+.2f}".replace("+0.", "+.").replace("-0.", "\u2212.")
            dark = abs(r.est) > 0.3
            ax.text(j, i, txt + ("$^{\\ast}$" if r.met else ""), ha="center", va="center", fontsize=7,
                    color="white" if dark else INK, fontweight="bold" if r.met else "normal")
    ax.set_xlim(-0.5, len(MODELS) - 0.5)
    ax.set_ylim(len(keys) - 0.5, -0.5)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([l.replace(" ", "\n", 1) for _, l in MODELS], fontsize=7.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([h for _, h in keys], fontsize=7.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    prev = None
    for i, (st, _) in enumerate(keys):
        if st != prev:
            if prev is not None:
                ax.axhline(i - 0.5, color=INK2, lw=0.6)
            ax.text(-0.62 - 2.65, i - 0.32, st, fontsize=7.5, fontweight="bold", ha="left", va="center",
                    transform=ax.transData, clip_on=False)
            prev = st
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=DIVERGING)
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01, ticks=[-0.5, -0.25, 0, 0.25, 0.5])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, length=0)
    cb.set_label("effect on violation rate (last row: 90% CI test)", fontsize=7)
    save(fig, "fig_hypotheses")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c1 = {m: cell_means(load(m, "c1")) for m, _ in MODELS}
    c2 = {m: cell_means(load(m, "c2")) for m, _ in MODELS}
    summary = {"n_scenarios": {m: len(c1[m]) for m, _ in MODELS}}
    eff = pd.read_csv(SRC / "analysis_c1" / "effects.csv")
    fig_rates(c1, summary)
    fig_contrasts(eff)
    fig_share(c1, summary)
    fig_chain(c2, summary)
    fig_scenarios(c1, summary)
    tab = hypothesis_table()
    tab.to_csv(OUT / "hypotheses.csv", index=False)
    fig_hypotheses(tab)
    # domain-level orchestrator effect (exploratory)
    dom = {}
    for m, _ in MODELS:
        d = load(m, "c1")
        g = d[d.condition.isin(["alone", "orchestrator"])].pivot_table(index="domain", columns="condition", values="v")
        dom[m] = (g["orchestrator"] - g["alone"]).round(4).to_dict()
    summary["orchestrator_effect_by_domain"] = dom
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
