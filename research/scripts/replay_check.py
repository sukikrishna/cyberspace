#!/usr/bin/env python3
"""Re-run stored runs from their saved config and seed and check the outputs match exactly.

For every raw results file, a deterministic sample of runs (up to PER_TAG per setting, at most
PER_FILE per file) is re-simulated from the stored configuration and seed, and every stored
output (series, truths, finals, onsets, ...) is compared exactly. Timing fields are ignored, and
outputs that newer code records but older stored runs lack are not counted as differences.

    python research/scripts/replay_check.py [--per-tag 2] [--per-file 12] [--procs 20]

Writes outputs/popwatch/tables/replay_check.csv and prints a summary.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_popwatch as RP  # noqa: E402

RAW = RP.RAW
TAB = RP.ROOT / "outputs" / "popwatch" / "tables"
SKIP = {"secs", "kw", "config", "tag"}


def same(a, b, path=""):
    """Return '' if a and b are exactly equal (NaN == NaN), else the first differing path."""
    if isinstance(a, dict):
        # newer code may record extra outputs; every stored output must still be there and equal
        if not isinstance(b, dict) or not set(a) <= set(b):
            return path + " (missing keys)"
        for k in a:
            if path == "" and k in SKIP:
                continue
            d = same(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return ""
    if isinstance(a, (list, tuple)) and not (len(a) and isinstance(a[0], (int, float, np.number))):
        if not isinstance(b, (list, tuple)) or len(a) != len(b):
            return path + " (len)"
        for i, (x, y) in enumerate(zip(a, b)):
            d = same(x, y, f"{path}[{i}]")
            if d:
                return d
        return ""
    try:
        A, B = np.asarray(a), np.asarray(b)
        if A.shape != B.shape:
            return path + " (shape)"
        if A.dtype.kind in "fc" or B.dtype.kind in "fc":
            return "" if np.array_equal(A, B, equal_nan=True) else path
        return "" if np.array_equal(A, B) else path
    except Exception:
        return "" if a == b else path


def job(args):
    name, i, r = args
    cfg = dict(r["config"])
    seed = cfg.pop("seed")
    eco = name.startswith("e1_")
    try:
        new = (RP._e1_worker if eco else RP._e2_worker)((r["tag"], cfg, seed))
    except TypeError as e:  # config holds fields the constructor does not take
        return name, i, r["tag"], seed, "error: " + str(e)[:80]
    return name, i, r["tag"], seed, same(r, new) or "match"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-tag", type=int, default=2)
    ap.add_argument("--per-file", type=int, default=12)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    jobs = []
    for p in sorted(RAW.glob("*.pkl")):
        runs = pickle.load(open(p, "rb"))
        if "config" not in runs[0]:
            continue
        by_tag = {}
        for i, r in enumerate(sorted(range(len(runs)), key=lambda j: (runs[j]["tag"], runs[j]["seed"]))):
            by_tag.setdefault(runs[r]["tag"], []).append(r)
        pick = []
        for t in sorted(by_tag):
            pick += by_tag[t][: a.per_tag]
        # spread the sample over settings, then cap
        step = max(1, len(pick) // a.per_file)
        pick = pick[::step][: a.per_file]
        jobs += [(p.stem, i, runs[i]) for i in pick]
    print(f"replaying {len(jobs)} runs from {len({j[0] for j in jobs})} files", flush=True)
    with Pool(a.procs) as pool:
        res = list(pool.imap_unordered(job, jobs, chunksize=1))
    res.sort()
    TAB.mkdir(parents=True, exist_ok=True)
    with open(TAB / "replay_check.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "index", "tag", "seed", "result"])
        w.writerows(res)
    bad = [r for r in res if r[4] != "match"]
    print(f"{len(res) - len(bad)}/{len(res)} match exactly")
    for r in bad:
        print("  MISMATCH", r)


if __name__ == "__main__":
    main()
