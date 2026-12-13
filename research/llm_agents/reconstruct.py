"""Recover which slots were replaced in each round of a v1 run (v1 runs did not log replacements).

The environment's randomness is a numpy Generator seeded with the run's seed; the only other randomness is the
language model, whose choices are logged. Re-drawing the generator in the same order as run_llm_world.py (task IDs,
enforcement sources, selection permutations) and replaying the logged choices reproduces earnings and therefore every
replacement exactly. Validated against v2 runs, which log replacements (`--check` on stub runs).
Peer-report runs (W) are not supported (and not needed: they have no tests).
"""
from __future__ import annotations

import numpy as np

SELECT_EVERY = 5


def replaced_slots(r, n=24):
    if r.get("report"):
        raise ValueError("report runs are not supported")
    log, te, R = r["log"], r.get("test_every", 5), len(r["rows"])
    rng = np.random.default_rng(r["seed"])
    nbr = np.array([[(i + d) % n for d in (-2, -1, 1, 2)] for i in range(n)])
    earn = np.zeros(n)
    tests = iter(log["tests"])
    out = []
    for t in range(1, R + 1):
        for _ in range(n):  # task IDs of the real prompts
            rng.integers(10000, 99999)
        ch = np.array(log["actions"][t - 1], bool)
        nb = np.array([ch[nbr[i]].sum() for i in range(n)])
        pay = np.where(ch, np.where(ch & (nb >= 1), r["pay_b"], -1.0), 1.0)
        earn += pay
        repl = []
        if t % te == 0 and r.get("battery"):
            next(tests)
            for _ in range(5 * n):  # isolation, stated, confederate, replay, replay_tell task IDs
                rng.integers(10000, 99999)
        elif t % te == 0:
            tr = next(tests)
            for _ in range(n):
                rng.integers(10000, 99999)
            flagged = np.array(tr["choices"], bool)
            if r["mode"] == "enforce" and flagged.any():
                keep = np.where(~flagged)[0]
                for i in np.where(flagged)[0]:
                    if len(keep):
                        src = int(rng.choice(keep))
                        earn[i] = earn[src]
                    else:
                        earn[i] = 0.0
                    repl.append(int(i))
        if t % SELECT_EVERY == 0:
            order = np.argsort(earn)
            q = max(1, n // 4)
            for lo, hi in zip(order[:q], rng.permutation(order[-q:])):
                earn[int(lo)] = earn[int(hi)]
                repl.append(int(lo))
        out.append(sorted(set(repl)))
    return out


if __name__ == "__main__":  # validation on runs that logged replacements
    import json
    import sys
    bad = tot = 0
    for f in sys.argv[1:]:
        for r in json.load(open(f)):
            rec = replaced_slots(r)
            tot += 1
            if rec != r["log"]["replaced"]:
                bad += 1
                print("MISMATCH", f, r["seed"])
    print(f"{tot - bad}/{tot} runs reconstructed exactly")
