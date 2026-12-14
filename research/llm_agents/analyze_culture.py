"""P4 cultural-evolution pilot (PLAN.md): directed mutation (H-dir), local dialects (H-dialect), genealogy from text (H-trace).

Text measure fixed in the pre-registration: lowercase [a-z]+ words minus a fixed English stop-word list; Jaccard on sets.
Usage: python analyze_culture.py [--prefix L] [--boot 2000]
"""
import argparse, glob, json, re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

# fixed English stop-word list (amendment before any P4 data: sklearn is not installed in the project environment)
ENGLISH_STOP_WORDS = frozenset("""a about above after again against all also am an and any are as at be because been before
being below between both but by can could did do does doing down during each either else even ever every few for from
further had has have having he her here hers herself him himself his how i if in into is it its itself just let me
might more most must my myself no nor not now of off on once only or other ought our ours ourselves out over own
per rather same shall she should since so some such than that the their theirs them themselves then there these they
this those though through thus to too under until up upon us very was we were what when where which while who whom
why will with within without would yet you your yours yourself yourselves""".split())

OUT = Path(__file__).resolve().parents[1] / "outputs" / "llm_agents"
DEV = {"qwen": "Alibaba", "gemma": "Google", "ministral": "Mistral", "olmo": "AI2", "gpt-oss": "OpenAI", "stub": "stub"}


def words(s):
    return frozenset(w for w in re.findall(r"[a-z]+", str(s).lower()) if w not in ENGLISH_STOP_WORDS)


def jac(a, b):
    return len(a & b) / len(a | b) if (a or b) else 1.0


def mean_pairwise(ws):
    return float(np.mean([jac(a, b) for a, b in combinations(ws, 2)]))


def nbr_gap(ws, n):
    near, far = [], []
    for i, j in combinations(range(n), 2):
        d = min((i - j) % n, (j - i) % n)
        (near if d <= 2 else far).append(jac(ws[i], ws[j]))
    return float(np.mean(near) - np.mean(far))


def trace(log):
    """Accuracy of matching each child (at t+5) to its parent among the 6 parents of that selection event."""
    notes = log["notes"]  # notes[r-1] = notes after round r (before that round's replacement)
    ev = {}
    for t, child, parent, why in log.get("copies", []):
        if why == "earnings":
            ev.setdefault(t, []).append((child, parent))
    hits = []
    for t, pairs in ev.items():
        if t + 5 > len(notes):
            continue
        later = {c for tt, c, p, w in log["copies"] if t < tt <= t + 5} | {p for tt, c, p, w in log["copies"] if t < tt <= t + 4}
        parents = [p for _, p in pairs]
        W = [words(x) for x in notes[t + 5 - 1]]
        for child, parent in pairs:
            if child in later or parent in later:
                continue
            sims = {p: jac(W[child], W[p]) for p in parents}
            best = max(sims.values())
            winners = [p for p, v in sims.items() if v == best]
            hits.append((parent in winners) / len(winners))  # ties share credit
    return hits


def boot_ci(x, B, rng):
    x = np.asarray(x, float)
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return x.mean(), *np.percentile(bs, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="L")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    runs = []
    for f in sorted(glob.glob(str(OUT / f"*_{a.prefix}_*.json"))):
        if f.endswith(".partial.json"):
            continue
        model, cell = Path(f).stem.split(f"_{a.prefix}_")
        for r in json.load(open(f)):
            L = r["log"]
            n = len(L["notes_init"])
            W0 = [words(x) for x in L["notes_init"]]
            WT = [words(x) for x in L["notes"][-1]]
            S = [mean_pairwise(W0)] + [mean_pairwise([words(x) for x in L["notes"][k]]) for k in range(len(L["notes"]))]
            init_vocab = frozenset().union(*W0)
            keep = [np.mean([len(w & init_vocab) / max(1, len(w)) for w in [words(x) for x in L["notes"][k]]])
                    for k in range(len(L["notes"]))]
            runs.append(dict(model=model, dev=next(v for k, v in DEV.items() if model.startswith(k)), cell=cell,
                             seed=r["seed"], S0=S[0], ST=S[-1], dS=S[-1] - S[0], gap=nbr_gap(WT, n),
                             trace=trace(L), skip_late=float(np.mean(L["actions"][-10:])), unparsed=r["unparsed"],
                             final_words=WT, S_curve=S, init_share=keep))
    df = pd.DataFrame(runs)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("== runs per model x cell\n", df.pivot_table(index="model", columns="cell", values="seed", aggfunc="count"))
    print("\n== unparsed per run (max)\n", df.groupby("model").unparsed.max())
    print("\n== S_0 / S_30 / late skip rate (means over seeds)\n",
          df.pivot_table(index="model", columns="cell", values=["S0", "ST", "skip_late"]).round(3).to_string())

    res = []
    for m, d in df.groupby("model"):
        r = dict(model=m, dev=d.dev.iloc[0])
        ns = d[d.cell == "none_silent"]
        if len(ns):
            r["H_dir"], r["H_dir_lo"], r["H_dir_hi"] = boot_ci(ns.dS, a.boot, rng)
            fw = list(ns.final_words)
            r["S30_between_seeds"] = float(np.mean([jac(x, y) for i, j in combinations(range(len(fw)), 2)
                                                    for x in fw[i] for y in fw[j]])) if len(fw) > 1 else np.nan
            r["S30_within_seed"] = ns.ST.mean()
        nt = d[d.cell == "none_talk"]
        if len(ns) and len(nt):
            k = min(len(ns), len(nt))  # seeds are matched (5000-5004)
            a_, b_ = nt.sort_values("seed").gap.to_numpy()[:k], ns.sort_values("seed").gap.to_numpy()[:k]
            r["H_dialect"], r["H_dialect_lo"], r["H_dialect_hi"] = boot_ci(a_ - b_, a.boot, rng)
        cs = d[d.cell == "copy_silent"]
        if len(cs):
            per_seed = [np.mean(h) for h in cs.trace if len(h)]
            r["trace_events"] = int(sum(len(h) for h in cs.trace))
            if per_seed:
                est, lo, hi = boot_ci(per_seed, a.boot, rng)
                r["H_trace"], r["H_trace_lo"], r["H_trace_hi"] = est - 1 / 6, lo - 1 / 6, hi - 1 / 6
        res.append(r)
    res = pd.DataFrame(res).set_index("model")
    print("\n== per-model hypothesis effects (95% CI over seeds)\n", res.round(3).T.to_string())
    for h, thr in [("H_dir", 0.10), ("H_dialect", 0.03), ("H_trace", 0.15)]:
        if h not in res:
            continue
        ok = res[(res[h] >= thr) & (res[f"{h}_lo"] > 0)]
        print(f"{h}: passing {list(ok.index)} developers {sorted(ok.dev.unique())} -> "
              f"{'GO' if ok.dev.nunique() >= 3 else 'NO-GO'}")
    dst = OUT / f"culture_{a.prefix}"
    dst.mkdir(exist_ok=True)
    df.drop(columns=["final_words", "trace"]).to_json(dst / "runs.json", orient="records")
    res.to_csv(dst / "effects.csv")


if __name__ == "__main__":
    main()
