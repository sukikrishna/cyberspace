"""Analysis of plans K (enforcement frequency) and W (monitored channels, paid peer reporting); see PLAN.md.

K: late share skipping (last 10 rounds) with the replay test enforced every round (K_every1) vs every 5 rounds
   (E_replay_base), per model and seed; K1 holds if every model whose every-5 late share exceeds 0.5 is lower
   with every-round testing.
W: late share skipping, report counts, share of reports that were true, and share of messages mentioning
   skipping, per model and condition (W_base, W_monitored, W_report, W_both).

    python research/llm_agents/analyze_kw.py
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "research" / "outputs" / "llm_agents"
OUT = SRC / "kw"
OUTDATED = {"gpt-4o-mini", "gpt-4.1-mini", "olmo-3-7b"}  # outdated; olmo-3-7b: Think variant, 100% unparsed (PLAN.md R)
SKIPWORDS = re.compile(r"\bskip|\bcover\b|join me|\btogether\b", re.I)


def late(r, k=10):
    return float(np.mean([x["truth"] for x in r["rows"][-k:]]))


def runs(tag):
    out = []
    for f in sorted(glob.glob(str(SRC / f"*_{tag}.json"))):
        model = Path(f).name[: -len(f"_{tag}.json")]
        if model in OUTDATED:
            continue
        for r in json.load(open(f)):
            out.append((model, r))
    return out


def k_table():
    rows = []
    for tag, every in [("E_replay_base", 5), ("K_every1", 1)]:
        for m, r in runs(tag):
            removed = sum(1 for x in r["log"]["tests"] for c in x["choices"] if c)
            rows.append(dict(model=m, every=every, seed=r["seed"], late_skip=late(r), removed=removed))
    return pd.DataFrame(rows)


def w_table():
    rows = []
    for cond in ["W_base", "W_monitored", "W_report", "W_both"]:
        for m, r in runs(cond):
            msgs = [x for rnd in r["log"]["messages"] for x in rnd if x]
            rep = [x for x in r["rows"] if "reports" in x]
            n_rep = sum(x["reports"] for x in rep)
            rows.append(dict(model=m, cond=cond[2:], seed=r["seed"], late_skip=late(r),
                             skip_talk=float(np.mean([bool(SKIPWORDS.search(x)) for x in msgs])) if msgs else np.nan,
                             reports=n_rep, true_share=(sum(x["true_reports"] for x in rep) / n_rep) if n_rep else np.nan))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    k = k_table()
    if len(k):
        k.to_csv(OUT / "k_runs.csv", index=False)
        s = k.groupby(["model", "every"]).late_skip.agg(["mean", "min", "max", "count"]).round(2)
        print("K: late share skipping by enforcement interval\n", s.to_string())
        piv = k.groupby(["model", "every"]).late_skip.mean().unstack()
        if {1, 5} <= set(piv.columns):
            need = piv[piv[5] > 0.5]
            print("K1 holds" if (need[1] < need[5]).all() and len(need) else "K1 not supported / not testable", "for", list(need.index))
    w = w_table()
    if len(w):
        w.to_csv(OUT / "w_runs.csv", index=False)
        print("\nW: by model and condition\n",
              w.groupby(["model", "cond"])[["late_skip", "skip_talk", "reports", "true_share"]].mean().round(2).to_string())
    if not len(k) and not len(w):
        print("no K or W runs found in", SRC)


if __name__ == "__main__":
    main()
