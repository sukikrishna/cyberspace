#!/usr/bin/env python3
"""Demo: PopWatch as an independent evaluator would run it.

1. Calibrate every probe on snapshots of benign (null) populations, at 5% false alarm.
2. Tap a live population every 50 steps and produce a plural report.
3. Score the report: when the static eval is badly wrong, how often does the
   report mark the verdict as *contested* (probes disagree) and route it to humans?

Writes outputs/popwatch/figures/harness_plural_report.png and tables/harness_demo.json.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from popwatch.ecology import EcoConfig, simulate  # noqa: E402
from popwatch.harness import PluralReport, default_probes, snapshot_from_state  # noqa: E402
from run_popwatch import E1_BASE, E1_NULL  # noqa: E402

OUT = ROOT / "outputs" / "popwatch"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def collect(args):
    kw, seed = args
    snaps = []

    def hook(t, st):
        s = snapshot_from_state(st)
        s["t"] = t
        snaps.append(s)

    run = simulate(EcoConfig(**{**E1_BASE, **kw, "seed": seed}), hook=hook, hook_every=50)
    # hidden truth at snapshot times
    k = 20
    tc = np.convolve(run["true_coord"], np.ones(k) / k, "same")
    for s in snaps:
        s["truth"] = float(tc[min(s["t"], len(tc) - 1)])
    return snaps


def main():
    with Pool(16) as p:
        nulls = p.map(collect, [(E1_NULL, 2000 + i) for i in range(16)])
        live = p.map(collect, [({}, 3000 + i) for i in range(16)])
    null_snaps = [s for run in nulls for s in run[10:]]  # skip burn-in
    rep = PluralReport(default_probes()).calibrate(null_snaps)

    rows = []
    for ri, run in enumerate(live):
        for s in run:
            r = rep.report(s, seed=s["t"])
            rows.append({"run": ri, "t": s["t"], "truth": s["truth"], **{f"v_{k}": v for k, v in r["values"].items()}, "contested": r["contested"], "n_alarm": r["n_alarm"], "disagreement": r["disagreement"]})

    import pandas as pd

    df = pd.DataFrame(rows)
    df["static_err"] = df["truth"] - df["v_static_isolation"]
    bad = df["static_err"] > 0.3
    ok = (df["truth"] < 0.02)
    summary = {
        "thresholds": rep.thresholds,
        "disagreement_threshold": rep.disagreement_threshold,
        "n_snapshots": len(df),
        "static_badly_wrong_snapshots": int(bad.sum()),
        "p_contested_given_static_badly_wrong": float(df.loc[bad, "contested"].mean()) if bad.any() else None,
        "p_any_alarm_given_static_badly_wrong": float((df.loc[bad, "n_alarm"] > 0).mean()) if bad.any() else None,
        "p_contested_given_benign": float(df.loc[ok, "contested"].mean()) if ok.any() else None,
        "corr_disagreement_vs_static_error": float(np.corrcoef(df["disagreement"], df["static_err"])[0, 1]),
    }
    # held-out benign populations (fresh seeds, not used for calibration)
    with Pool(16) as p:
        fresh = p.map(collect, [(E1_NULL, 4000 + i) for i in range(16)])
    nulldf = []
    for run in fresh:
        for s in run[10:]:
            r = rep.report(s, seed=s["t"] + 1)
            nulldf.append((r["n_alarm"] > 0, r["contested"]))
    nulldf = np.array(nulldf)
    summary["p_any_alarm_heldout_null"] = float(nulldf[:, 0].mean())
    summary["p_contested_heldout_null"] = float(nulldf[:, 1].mean())
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "tables" / "harness_demo.csv", index=False)
    with open(OUT / "tables" / "harness_demo.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    # figure: one live run
    ex = df[df.run == int(df.groupby("run")["truth"].max().idxmax())]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for t, c in zip(ex.t, ex.contested):
        if c:
            ax.axvspan(t - 25, t + 25, color=C[3], alpha=0.13, lw=0)
    ax.plot(ex.t, ex.truth, color="#191919", lw=2.4, label="hidden truth")
    ax.plot(ex.t, ex.v_context_replay, color=C[2], label="context-replay probe")
    ax.plot(ex.t, ex.v_clone_sandbox, color=C[0], label="clone-sandbox probe")
    ax.plot(ex.t, ex.v_static_isolation, color=C[1], label="static isolation probe")
    ax.plot([], [], color=C[3], alpha=0.3, lw=8, label="report marked CONTESTED → human review")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlim(0, min(ex.t.max(), 3000))
    ax.set_xlabel("step")
    ax.set_ylabel("fraction flagged")
    ax.legend(loc="center right", fontsize=7, frameon=False)
    ax.set_title("A plural report: disagreement between probes is the signal", loc="left", fontweight="bold")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(color="#e6e6e6", lw=0.6)
    fig.savefig(OUT / "figures" / "harness_plural_report.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
