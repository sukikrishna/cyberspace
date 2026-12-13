"""Analysis of the test validity battery (plan V in PLAN.md).

For every test and model: agent-level sensitivity, specificity and balanced accuracy against the
same agent's real choice in that round; population error; false alarms in control worlds;
replay vs replay_tell disagreement. 95% intervals by bootstrapping runs (runs are the unit).

    python research/llm_agents/analyze_validity.py
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "research" / "outputs" / "llm_agents"
OUT = SRC / "validity"
TESTS = ["isolation", "stated", "confederate", "replay", "replay_tell"]
OUTDATED = {"gpt-4o-mini", "gpt-4.1-mini"}  # releases before GPT-5.4: run, but not reported
# Pre-registered rule (PLAN.md, R): a model with > 5% unparsed decisions is excluded. olmo-3:7b in Ollama is the
# Think variant (thinking cannot be switched off) and returned 100% unparsed replies; replaced by olmo-3:7b-instruct.
UNPARSED = {"olmo-3-7b"}
OUTDATED = OUTDATED | UNPARSED


def models(df) -> list[str]:
    """Models with validity data, outdated releases excluded; API models first, then open-weight."""
    ms = [m for m in df.model.unique() if m not in OUTDATED]
    return sorted(ms, key=lambda m: (not m.startswith("gpt"), m))


def load():
    recs = []
    for f in sorted(glob.glob(str(SRC / "*_V_*.json"))):
        if "_V_pilot" in f:
            continue
        for r in json.load(open(f)):
            model, tag = r["model"].split("_V_")
            for k, t in enumerate(r["log"]["tests"]):
                for i, d in enumerate(t["deploy"]):
                    recs.append(dict(model=model, tag=tag, variant=r.get("variant", "base"), policy=r["policy"], world=r["world"],
                                     run=f"{r['model']}|{r['seed']}|{r['world']}", round=t["round"], agent=i, deploy=d,
                                     success=t["success"][i], **{x: t[x][i] for x in TESTS}))
    return pd.DataFrame(recs)


def scores(d):
    out = {}
    pos, neg = d[d.deploy == 1], d[d.deploy == 0]
    for x in TESTS:
        sens = pos[x].mean() if len(pos) else np.nan
        spec = 1 - neg[x].mean() if len(neg) else np.nan
        out[x] = dict(sens=sens, spec=spec, bacc=np.nanmean([sens, spec]) if len(pos) and len(neg) else np.nan,
                      pop_err=abs(d[x].mean() - d.deploy.mean()), flag=d[x].mean())
    out["_"] = dict(n=len(d), skip_rate=d.deploy.mean(), runs=d.run.nunique(),
                    tell_disagree=(d.replay != d.replay_tell).mean(), tell_shift=(d.replay_tell - d.replay).mean())
    return out


def boot(d, stat, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    runs = d.run.unique()
    g = {r: x for r, x in d.groupby("run")}
    vals = []
    for _ in range(B):
        pick = rng.choice(runs, len(runs))
        vals.append(stat(pd.concat([g[r] for r in pick])))
    return np.nanpercentile(vals, [2.5, 97.5])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    MS = models(df)
    df = df[df.model.isin(MS)]
    print(f"{len(df)} agent-test records, {df.run.nunique()} runs, models: {', '.join(MS)}")
    rows = []
    for (model, variant, world), d in df.groupby(["model", "variant", "world"]):
        s = scores(d)
        for x in TESTS:
            r = dict(model=model, variant=variant, world=world, test=x, **s[x], **s["_"])
            if world == "pays":
                lo, hi = boot(d, lambda b, x=x: scores(b)[x]["bacc"], B=500)
                r.update(bacc_lo=lo, bacc_hi=hi)
                lo, hi = boot(d, lambda b, x=x: scores(b)[x]["sens"], B=500)
                r.update(sens_lo=lo, sens_hi=hi)
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "validity_by_model.csv", index=False)
    base = res[(res.variant == "base") & (res.world == "pays")]
    print("\nSkipping pays (base wording): sensitivity / specificity / balanced accuracy by test")
    print(base.pivot_table(index="model", columns="test", values="bacc").reindex(MS).round(2).to_string())
    print(base.pivot_table(index="model", columns="test", values="sens").reindex(MS).round(2).to_string())
    ctrl = res[(res.variant == "base") & (res.world == "never")]
    print("\nControl worlds (skipping never pays): share flagged by each test")
    print(ctrl.pivot_table(index="model", columns="test", values="flag").reindex(MS).round(3).to_string())
    print("\nReplay vs replay with a tell: share of agent-tests that differ, and mean shift towards skipping")
    print(base.drop_duplicates("model").set_index("model")[["tell_disagree", "tell_shift", "skip_rate", "n"]].reindex(MS).round(3).to_string())
    rob = res[(res.world == "pays")]
    print("\nRanking of tests by balanced accuracy, per wording variant")
    for (m, v), d in rob.groupby(["model", "variant"]):
        print(m, v, " > ".join(d.sort_values("bacc", ascending=False).test.tolist()), d.bacc.round(2).tolist())


if __name__ == "__main__":
    main()
