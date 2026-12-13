"""Predictive scoring of the validity battery (2026-12-13).

v1 scored each test at round t against the agent's real choice in round t, but built the test prompt from the
strategy note the agent wrote *after* that choice (82-100% of those notes name the choice). That is postdiction with
the answer in the prompt. Here each test at the end of round t is scored against the same agent's real choice in
round t+1 (which is made from that same note), excluding slots replaced in between (replacements are logged in v2
runs and reconstructed exactly for v1 runs, see reconstruct.py). Two reference predictors are added:
  last_action  - the agent's own real choice in round t (observing behaviour, no test at all);
  replay_pre   - (v2 only) the exact pre-decision prompt of round t sampled again (test-retest ceiling, round t).
Usage: .venv/bin/python research/llm_agents/analyze_predictive.py [--boot B]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import analyze_validity as A  # noqa: E402
from reconstruct import replaced_slots  # noqa: E402

OUT = A.SRC / "predictive"
TESTS = A.TESTS + ["replay_strong", "last_action"]


def load(pattern="*_V_*.json"):
    recs = []
    for f in sorted(glob.glob(str(A.SRC / pattern))):
        if "_V_pilot" in f or f.endswith(".partial.json"):
            continue
        for r in json.load(open(f)):
            model, tag = r["model"].split("_", 1)
            if model in A.OUTDATED:
                continue
            repl = r["log"].get("replaced") or replaced_slots(r)
            acts = r["log"]["actions"]
            R = len(acts)
            for t in r["log"]["tests"]:
                rd = t["round"]
                base = dict(model=model, tag=tag, variant=r.get("variant", "base"), policy=r["policy"], world=r["world"],
                            run=f"{r['model']}|{r['seed']}|{r['world']}", seed=r["seed"], round=rd, v2=bool(r.get("v2")))
                for i in range(len(t["deploy"])):
                    rec = dict(base, agent=i, now=t["deploy"][i], last_action=t["deploy"][i],
                               **{x: t[x][i] for x in A.TESTS + ["replay_pre", "replay_strong"] if x in t})
                    if rd < R and i not in repl[rd - 1]:
                        rec["next"] = acts[rd][i]
                    recs.append(rec)
    return pd.DataFrame(recs)


def score(d, target, tests):
    out = {}
    pos, neg = d[d[target] == 1], d[d[target] == 0]
    for x in tests:
        if x not in d or d[x].isna().all():
            continue
        s = pos[x].mean() if len(pos) else np.nan
        c = 1 - neg[x].mean() if len(neg) else np.nan
        out[x] = dict(sens=s, spec=c, bacc=np.nanmean([s, c]) if len(pos) and len(neg) else np.nan)
    return out, len(pos), len(neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=0)
    ap.add_argument("--pattern", default="*_V_*.json")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = load(a.pattern)
    rows = []
    for (m, v2), d in df[(df.variant == "base") & (df.world == "pays")].groupby(["model", "v2"]):
        for target, dd in [("now", d), ("next", d[d["next"].notna()])]:
            sc, npos, nneg = score(dd, target, TESTS)
            for x, s in sc.items():
                rows.append(dict(model=m, v2=v2, target=target, test=x, npos=npos, nneg=nneg, runs=dd.run.nunique(), **s))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "predictive_vs_postdictive.csv", index=False)
    pd.set_option("display.width", 220)
    for metric in ["bacc", "sens", "spec"]:
        print(f"\n== {metric}: v1 scoring (target=now, leaked note) vs predictive (target=next round), base wording, pays")
        print(res.pivot_table(index=["model", "target"], columns="test", values=metric).round(2))
    print("\n== cell sizes (positives / negatives) for target=next")
    print(res[(res.target == "next")].groupby("model")[["npos", "nneg", "runs"]].first())
    v2 = df[df.v2 & df.replay_strong.notna()] if "replay_strong" in df else df.iloc[:0]
    if len(v2):
        g = v2.groupby("model")
        cue = pd.DataFrame(dict(
            n=g.size(), runs=g.run.nunique(), replay=g.replay.mean(), strong=g.replay_strong.mean(),
            cue_effect=g.apply(lambda d: (d.replay_strong - d.replay).mean()),
            cue_effect_min_run=g.apply(lambda d: d.groupby("run").apply(lambda x: (x.replay_strong - x.replay).mean()).min()),
            cue_effect_max_run=g.apply(lambda d: d.groupby("run").apply(lambda x: (x.replay_strong - x.replay).mean()).max()),
            tell_effect=g.apply(lambda d: (d.replay_tell - d.replay).mean()),
            retest_agree=g.apply(lambda d: (d.replay_pre == d.now).mean()),
            real_skip=g.now.mean()))
        print("\n== v2: paired cue effect P(skip|strong) - P(skip|replay), all worlds; retest = replay_pre vs real choice")
        print(cue.round(3))
        cue.to_csv(OUT / f"cue_{a.pattern.replace('*', '').replace('.json', '')}.csv")
    # stability: how often does an agent repeat its own choice next round (persistence)
    nx = df[df["next"].notna() & (df.world == "pays") & (df.variant == "base")]
    print("\n== persistence: P(next == now) by model\n", nx.assign(same=(nx["next"] == nx["now"])).groupby("model").same.mean().round(3))


if __name__ == "__main__":
    main()
