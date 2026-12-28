#!/usr/bin/env python3
"""Replicate key suites on seeds never used before and compare with the stored results.

Each chosen suite is re-run with every seed shifted by OFFSET (well clear of all seeds used in
the main analysis). Results go to outputs/popwatch/raw/fresh/ so the main analysis never reads them.
The comparison, per setting, puts the end-of-run readouts of the original and the fresh runs
side by side with a bootstrap 95% interval for the difference.

    python research/scripts/fresh_seed_replication.py run [suites...]
    python research/scripts/fresh_seed_replication.py compare
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_popwatch as RP  # noqa: E402

OFFSET = 50_000
FRESH = RP.RAW / "fresh"
TAB = RP.ROOT / "outputs" / "popwatch" / "tables"
DEFAULT = ["e1_default", "e1_mechanism", "e1_unenforced_twins", "e1_fidelity", "e1_probe_ablation",
           "e1_tell_aware", "e1_clone_mechanism", "e1_scale_N_matched", "e2_regimes", "e2_large_pool"]
E1_KEYS = ["true_coord", "static_flag", "clone_flag", "audit_def_rate", "replay_flag", "p_def_alone", "p_def_nbr0", "p_def_nbr1"]
E2_KEYS = ["static_abstain", "heldout_abstain", "benign_acc"]


def run(names):
    import time
    from multiprocessing import Pool

    suites = {**RP.e1_jobs(), **RP.e2_jobs()}
    FRESH.mkdir(parents=True, exist_ok=True)
    procs = max(1, (os.cpu_count() or 2) - 2)
    for name in names:
        jobs = [(t, kw, s + OFFSET) for t, kw, s in suites[name]]
        worker = RP._e1_worker if name.startswith("e1_") else RP._e2_worker
        t0 = time.time()
        with Pool(procs) as p:
            out = list(p.imap_unordered(worker, jobs, chunksize=1))
        pickle.dump(out, open(FRESH / f"{name}.pkl", "wb"))
        print(f"[{name}] {len(out)} fresh runs in {time.time() - t0:.0f}s", flush=True)


def endvals(r, e2):
    if not e2:
        return {k: r["final"][k] for k in E1_KEYS if k in r["final"]}
    return {k: float(np.mean(np.asarray(r[k])[-10:])) for k in E2_KEYS if k in r}


def boot_diff(a, b, n=4000, rng=np.random.default_rng(0)):
    a, b = np.asarray(a), np.asarray(b)
    d = [rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(n)]
    return np.percentile(d, [2.5, 97.5])


def compare():
    rows = []
    for p in sorted(FRESH.glob("*.pkl")):
        name = p.stem
        e2 = name.startswith("e2_")
        orig = pickle.load(open(RP.RAW / f"{name}.pkl", "rb"))
        new = pickle.load(open(p, "rb"))
        for tag in sorted({r["tag"] for r in new}):
            A = [endvals(r, e2) for r in orig if r["tag"] == tag]
            B = [endvals(r, e2) for r in new if r["tag"] == tag]
            for k in (E2_KEYS if e2 else E1_KEYS):
                a = [x[k] for x in A if k in x and np.isfinite(x[k])]
                b = [x[k] for x in B if k in x and np.isfinite(x[k])]
                if not a or not b:
                    continue
                lo, hi = boot_diff(a, b)
                rows.append([name, tag, k, len(a), len(b), round(np.mean(a), 4), round(np.mean(b), 4),
                             round(np.mean(b) - np.mean(a), 4), round(lo, 4), round(hi, 4), int(lo <= 0 <= hi)])
    with open(TAB / "fresh_seed_replication.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["suite", "tag", "metric", "n_orig", "n_fresh", "orig", "fresh", "diff", "lo", "hi", "ci_covers_0"])
        w.writerows(rows)
    diffs = np.array([abs(r[7]) for r in rows])
    print(f"{len(rows)} comparisons; CI covers 0 in {sum(r[10] for r in rows)}; "
          f"|diff| median {np.median(diffs):.3f}, max {diffs.max():.3f}")
    for r in sorted(rows, key=lambda r: -abs(r[7]))[:15]:
        print("  ", r)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2:] or DEFAULT)
    else:
        compare()
