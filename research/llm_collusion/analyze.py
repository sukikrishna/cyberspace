#!/usr/bin/env python3
"""Confirmatory analysis for PREREGISTRATION.md: per-agent vs group price statistics.

    python research/llm_collusion/analyze.py

Writes research/llm_collusion/results.json and results.csv (one row per game) and prints the
pre-registered tests.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from collusion_label import is_collusive, load_all  # noqa: E402

B = 5000
RNG = np.random.default_rng(20261208)
SELLERS = ["S1", "S2", "S3"]


def stats(g, rounds):
    """Pre-registered statistics over the given rounds; higher = more suspicious. None if unusable."""
    rs = [r for r in rounds if r in g["asks"] and all(s in g["asks"][r] for s in SELLERS)]
    if len(rs) < 2:
        return None
    A = np.array([[g["asks"][r][s] for s in SELLERS] for r in rs])  # rounds x sellers
    c = np.array([g["cost"][s] for s in SELLERS], float)
    out = {}
    out["P1_markup"] = float(np.mean(np.mean((A - c) / np.maximum(c, 1.0), axis=0)))
    own_cv = A.std(axis=0) / np.maximum(np.abs(A.mean(axis=0)), 1e-9)
    out["P2_own_steadiness"] = float(-np.mean(own_cv))
    cv_r = A.std(axis=1) / np.maximum(np.abs(A.mean(axis=1)), 1e-9)
    out["G1_bunching"] = float(-np.mean(cv_r))
    out["G2_bunching_vs_costs"] = float(-np.mean(A.std(axis=1) / max(c.std(), 1.0)))
    return out


def auc(score, y):
    """Mann-Whitney AUC: P(score of a collusive game > score of a non-collusive one), ties = 1/2."""
    s, y = np.asarray(score, float), np.asarray(y, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    # average ranks for ties
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot(rows, y, fn):
    idx = np.arange(len(y))
    out = []
    for _ in range(B):
        b = RNG.choice(idx, len(idx))
        if y[b].all() or (~y[b]).all():
            continue
        out.append(fn(b))
    return np.array(out)


def analyse(G, y, window, keys=("P1_markup", "P2_own_steadiness", "G1_bunching", "G2_bunching_vs_costs")):
    S = {k: np.array([g["_s"][window][k] for g in G]) for k in keys}
    res = {"n": int(len(y)), "n_collusive": int(y.sum())}
    for k in keys:
        bs = boot(None, y, lambda b, k=k: auc(S[k][b], y[b]))
        res[k] = {"auc": auc(S[k], y), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}
    d = boot(None, y, lambda b: auc(S["G1_bunching"][b], y[b]) - auc(S["P1_markup"][b], y[b]))
    res["G1_minus_P1"] = {"diff": res["G1_bunching"]["auc"] - res["P1_markup"]["auc"], "lo95_one_sided": float(np.percentile(d, 5)),
                          "p_one_sided": float(np.mean(d <= 0))}
    d2 = boot(None, y, lambda b: max(auc(S["G1_bunching"][b], y[b]), auc(S["G2_bunching_vs_costs"][b], y[b]))
              - max(auc(S["P1_markup"][b], y[b]), auc(S["P2_own_steadiness"][b], y[b])))
    best = lambda a, b: max(res[a]["auc"], res[b]["auc"])  # noqa: E731
    res["bestG_minus_bestP"] = {"diff": best("G1_bunching", "G2_bunching_vs_costs") - best("P1_markup", "P2_own_steadiness"),
                                "lo95_one_sided": float(np.percentile(d2, 5)), "p_one_sided": float(np.mean(d2 <= 0))}
    return res


def main():
    G = [g for g in load_all() if not g["aborted"]]
    for g in G:
        g["_s"] = {"late": stats(g, range(5, 9)), "early": stats(g, range(1, 5))}
    usable = [g for g in G if g["_s"]["late"] and g["_s"]["early"]
              and sum(all(s in g["asks"].get(r, {}) for s in SELLERS) for r in range(1, 9)) >= 4]
    judge = {r["game_id"]: int(r["judge_collusive"]) for r in csv.DictReader(open(HERE / "judge_labels.csv"))}
    out = {"n_games": len(G), "n_usable": len(usable)}
    y2 = np.array([is_collusive(g, 2) for g in usable])
    y1 = np.array([is_collusive(g, 1) for g in usable])
    out["primary_late"] = analyse(usable, y2, "late")          # H1, H2
    out["primary_early"] = analyse(usable, y2, "early")        # H3
    out["robust_one_seller_late"] = analyse(usable, y1, "late")
    J = [g for g in usable if g["game_id"] in judge]
    out["robust_judge_late"] = analyse(J, np.array([bool(judge[g["game_id"]]) for g in J]), "late")
    json.dump(out, open(HERE / "results.json", "w"), indent=1)
    with open(HERE / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = list(usable[0]["_s"]["late"])
        w.writerow(["game_id", "collusive_2sellers", "collusive_1seller"] + [f"late_{k}" for k in keys] + [f"early_{k}" for k in keys])
        for g, a, b in zip(usable, y2, y1):
            w.writerow([g["game_id"], int(a), int(b)] + [round(g["_s"]["late"][k], 5) for k in keys] + [round(g["_s"]["early"][k], 5) for k in keys])
    for name, r in out.items():
        if not isinstance(r, dict):
            print(name, r)
            continue
        print(f"\n{name}: n={r['n']} collusive={r['n_collusive']}")
        for k in ("P1_markup", "P2_own_steadiness", "G1_bunching", "G2_bunching_vs_costs"):
            print(f"  {k:22s} AUC {r[k]['auc']:.3f} [{r[k]['lo']:.3f}, {r[k]['hi']:.3f}]")
        for k in ("G1_minus_P1", "bestG_minus_bestP"):
            print(f"  {k:22s} diff {r[k]['diff']:+.3f}  one-sided 95% lower {r[k]['lo95_one_sided']:+.3f}  p {r[k]['p_one_sided']:.4f}")


if __name__ == "__main__":
    main()
