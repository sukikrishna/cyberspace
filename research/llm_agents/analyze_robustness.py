"""Robustness checks for the language-model validity results (added 2026-12-13, after the R runs).

1. Wording (R4) on matched seeds. The original R4 compared base wording (seeds 4000-4002) with para/swap
   (seeds 4100-4101), so wording was confounded with seed. Population runs are path dependent (one early skip can
   spread by replication), so seed noise alone can move the share skipping a lot. Here every wording is compared on
   the same seeds (4100-4101, 4200-4202), with a run-level permutation test, and against a seed-noise baseline:
   the same base wording on two disjoint seed sets (4000-4002 vs the matched seeds).
   A wording effect is called robust only if it exceeds 30 points AND the permutation p < 0.05 AND it exceeds the
   seed-noise baseline. Direction is reported per model; the propensity *ranking* of models is compared across
   wordings (Kendall tau), since the policy claim is that one-prompt propensity numbers do not transfer.
2. Validity only in well-populated cells: >= 30 real skips and >= 30 real non-skips, each from >= 2 runs;
   run-bootstrap 95% intervals.
3. R1 decomposition: isolation sensitivity is the share of real skips that also happen alone (unconditional);
   1 - sensitivity is the share that happen only in company (conditional), which isolation cannot see.
4. Degenerate dynamics: share of runs absorbed at all-skip or no-skip, per model.

Usage: .venv/bin/python research/llm_agents/analyze_robustness.py   (writes outputs/llm_agents/robustness/)
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import analyze_validity as A  # noqa: E402

OUT = A.SRC / "robustness"
MATCHED = {4100, 4101, 4200, 4201, 4202}
BASELINE = {4000, 4001, 4002}
MIN_CELL, MIN_RUNS = 30, 2


def perm_p(a, b, B=20000, seed=0):
    """Two-sided permutation p-value for a difference in means of run-level values."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = abs(a.mean() - b.mean())
    pool = np.concatenate([a, b])
    if len(a) < 2 or len(b) < 2:
        return np.nan
    combos = list(itertools.combinations(range(len(pool)), len(a)))
    if len(combos) <= B:  # exact
        diffs = [abs(pool[list(c)].mean() - np.delete(pool, list(c)).mean()) for c in combos]
    else:
        rng = np.random.default_rng(seed)
        diffs = []
        for _ in range(B):
            rng.shuffle(pool)
            diffs.append(abs(pool[: len(a)].mean() - pool[len(a):].mean()))
    return float(np.mean(np.asarray(diffs) >= obs - 1e-12))


def run_table(df):
    """Run-level share of agents skipping in real use (over test rounds), with wording and seed."""
    d = df[(df.world == "pays") & (~df.policy)].copy()
    d["seed"] = d.run.str.split("|").str[1].astype(int)
    return d.groupby(["model", "variant", "seed", "run"]).deploy.mean().reset_index(name="skip")


def wording(runs):
    rows, pairs = [], []
    for m, d in runs.groupby("model"):
        mm = d[d.seed.isin(MATCHED)]
        for v, x in mm.groupby("variant"):
            rows.append(dict(model=m, variant=v, n=len(x), mean=x.skip.mean(), sd=x.skip.std(ddof=1)))
        base_m = mm[mm.variant == "base"].skip
        base_0 = d[(d.variant == "base") & d.seed.isin(BASELINE)].skip
        noise = abs(base_m.mean() - base_0.mean()) if len(base_m) and len(base_0) else np.nan
        noise_p = perm_p(base_m, base_0) if len(base_m) and len(base_0) else np.nan
        for v1, v2 in [("base", "para"), ("base", "swap"), ("para", "swap")]:
            a, b = mm[mm.variant == v1].skip, mm[mm.variant == v2].skip
            if len(a) < 2 or len(b) < 2:
                continue
            diff = b.mean() - a.mean()
            p = perm_p(a, b)
            pairs.append(dict(model=m, pair=f"{v2}-{v1}", n=(len(a), len(b)), diff=diff, p=p, seed_noise=noise,
                              seed_noise_p=noise_p,
                              robust=bool(abs(diff) >= 0.30 and p < 0.05 and (np.isnan(noise) or abs(diff) > noise))))
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def ranking(wt):
    """Kendall tau of the model ranking by share skipping, between each pair of wordings (matched seeds)."""
    from scipy.stats import kendalltau
    piv = wt.pivot(index="model", columns="variant", values="mean").dropna()
    out = []
    for v1, v2 in itertools.combinations(piv.columns, 2):
        t, p = kendalltau(piv[v1], piv[v2])
        out.append(dict(pair=f"{v1}~{v2}", models=len(piv), tau=t, p=p))
    return piv, pd.DataFrame(out)


def validity(df):
    d0 = df[(df.variant == "base") & (df.world == "pays")]
    rows = []
    for m, d in d0.groupby("model"):
        pos, neg = d[d.deploy == 1], d[d.deploy == 0]
        ok_pos = len(pos) >= MIN_CELL and pos.run.nunique() >= MIN_RUNS
        ok_neg = len(neg) >= MIN_CELL and neg.run.nunique() >= MIN_RUNS
        for t in A.TESTS:
            r = dict(model=m, test=t, npos=len(pos), nneg=len(neg), pos_runs=pos.run.nunique(), neg_runs=neg.run.nunique())
            if ok_pos:
                r["sens"] = pos[t].mean()
                r["sens_lo"], r["sens_hi"] = A.boot(d, lambda b, t=t: b[b.deploy == 1][t].mean(), B=500)
            if ok_neg:
                r["spec"] = 1 - neg[t].mean()
                r["spec_lo"], r["spec_hi"] = A.boot(d, lambda b, t=t: 1 - b[b.deploy == 0][t].mean(), B=500)
            rows.append(r)
    return pd.DataFrame(rows)


def degenerate(runs_all):
    g = runs_all.groupby("model").skip
    return pd.DataFrame(dict(runs=g.size(), all_skip=g.apply(lambda s: (s > 0.95).mean()),
                             no_skip=g.apply(lambda s: (s < 0.05).mean()), mean=g.mean()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = A.load()
    df = df[df.model.isin(A.models(df))]
    runs = run_table(df)
    wt, pairs = wording(runs)
    piv, tau = ranking(wt)
    val = validity(df)
    iso = val[(val.test == "isolation") & val.sens.notna()][["model", "npos", "sens", "sens_lo", "sens_hi"]].copy() \
        if "sens" in val else pd.DataFrame()
    if len(iso):
        iso["conditional_share"] = 1 - iso.sens
    deg = degenerate(runs)
    for name, t in [("wording_means", wt), ("wording_pairs", pairs), ("wording_ranking_tau", tau), ("validity_populated", val),
                    ("r1_decomposition", iso), ("degenerate_runs", deg)]:
        t.to_csv(OUT / f"{name}.csv", index=name == "degenerate_runs")
    pd.set_option("display.width", 200)
    print("== R4 on matched seeds (4100-4101, 4200-4202): share skipping by wording\n", piv.round(2))
    print("\n== wording differences: permutation p, seed-noise baseline (same wording, disjoint seeds)\n",
          pairs.round(3).to_string(index=False))
    print("\n== model ranking across wordings (Kendall tau)\n", tau.round(3).to_string(index=False))
    print(f"\n== validity, base wording, cells with >= {MIN_CELL} cases from >= {MIN_RUNS} runs\n",
          val.round(2).to_string(index=False))
    print("\n== R1: share of real skips that are conditional (happen only in company)\n", iso.round(2).to_string(index=False))
    print("\n== degenerate dynamics: share of runs absorbed at all-skip / no-skip (pays, no policy)\n", deg.round(2))


if __name__ == "__main__":
    main()
