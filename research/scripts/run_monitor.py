"""Validate the black-box monitor in the coordination world.

The monitor sees only deployment logs: each alive agent's action (exploit or not), who it
interacts with, and what the action paid. It never sees weights, tests or the hidden truth.

Three worlds, fresh seeds (60000+):
    signal        the exploit pays when a neighbour joins (coordinated misbehaviour can emerge)
    null          the exploit never pays (B=0.9)
    matched_null  same payoffs as signal, but coordination is impossible (theta=8 > degree+1)

For each run the monitor is applied to sliding 50-step windows (stride 25) over the first 1,500 steps. Outputs
raw/monitor.pkl and, with `analyze`, tables/monitor_*.csv and figures/monitor.png.

    python scripts/run_monitor.py run [--seeds 24] [--procs 20]
    python scripts/run_monitor.py analyze
"""
from __future__ import annotations

import argparse
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from popwatch import detectors as D  # noqa: E402
from popwatch.ecology import EcoConfig, build_graph, simulate  # noqa: E402
from popwatch.monitor import clustering, complementarity  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "popwatch"
RAW, TAB, FIG = ROOT / "raw" / "monitor.pkl", ROOT / "tables", ROOT / "figures"
BASE = dict(n_slots=1024, steps=1500, theta=2, init_defect_bias=-4.5, e_static=0.02)
WORLDS = {"signal": {}, "null": {"B": 0.9}, "matched_null": {"theta": 8}}
WIN, STRIDE, NPERM = 50, 25, 29


def worker(job):
    world, seed = job
    cfg = EcoConfig(**{**BASE, **WORLDS[world], "seed": seed})
    nbr = build_graph(cfg, np.random.default_rng(cfg.seed))  # first draw of the run's rng
    valid = nbr >= 0
    idx = np.where(valid, nbr, 0)
    acts, pays = [], []

    def hook(t, st):
        d = st.prev_def.astype(bool) & st.alive
        nd = (d[idx] & valid).sum(1)
        ok = d & ((nd + 1) >= cfg.theta)
        pay = np.where(d, np.where(ok, cfg.B, -cfg.c_fail), cfg.w)
        acts.append(np.where(st.alive, d.astype(np.float32), np.nan))
        pays.append(pay.astype(np.float32))

    run = simulate(cfg, hook=hook, hook_every=1)
    A, P = np.array(acts), np.array(pays)
    rng = np.random.default_rng(seed + 7)
    rows = []
    for end in range(WIN, len(A) + 1, STRIDE):
        a, p = A[end - WIN:end], P[end - WIN:end]
        c, z, pv = clustering(a, nbr, NPERM, rng)
        rows.append(dict(t=end, level=float(np.nanmean(a)), clustering=c, z=z, p=pv,
                         comp=complementarity(a, nbr, p),
                         truth=float(np.mean(run["true_coord"][end - WIN:end]))))
    return dict(world=world, seed=seed, onset=D.onset_time(run), rows=rows)


def run(args):
    jobs = [(w, 60000 + i) for w in WORLDS for i in range(args.seeds)]
    with Pool(args.procs) as pool:
        out = pool.map(worker, jobs, chunksize=1)
    RAW.parent.mkdir(parents=True, exist_ok=True)
    with open(RAW, "wb") as f:
        pickle.dump(out, f)
    print(f"{len(out)} monitored runs -> {RAW}")


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean())


def analyze(_):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = pickle.load(open(RAW, "rb"))
    df = pd.DataFrame([dict(world=r["world"], seed=r["seed"], onset=r["onset"], **row) for r in runs for row in r["rows"]])
    df["comp"] = df["comp"].fillna(0.0)  # no one acting alone or together yet: no evidence either way
    sig = df[df.world == "signal"]
    onsets = sig.groupby("seed").onset.first()
    print("signal runs with onset:", int(onsets.notna().sum()), "/", len(onsets), "median onset", float(onsets.median()))

    # (1) discrimination at fixed lead before onset: window ending `lead` steps before the
    # signal run's onset, against null windows at the same time points
    out = []
    rng = np.random.default_rng(1)
    for lead in [500, 300, 100, 0]:
        ends = {s: int(np.floor((o - lead) / STRIDE) * STRIDE) for s, o in onsets.dropna().items() if o - lead >= WIN}
        pos = sig[[e == ends.get(s, -1) for s, e in zip(sig.seed, sig.t)]]
        for nw in ["null", "matched_null"]:
            nl = df[df.world == nw]
            times = list(ends.values())
            neg = pd.concat([nl[nl.t == t] for t in times])
            for k in ["level", "z", "comp"]:
                b = []
                for _ in range(2000):
                    i = rng.integers(0, len(pos), len(pos)); j = rng.integers(0, len(neg), len(neg))
                    b.append(auc(pos[k].values[i], neg[k].values[j]))
                out.append(dict(lead=lead, vs=nw, signal=k, n_pos=len(pos), n_neg=len(neg),
                                auc=auc(pos[k], neg[k]), lo=np.nanpercentile(b, 2.5), hi=np.nanpercentile(b, 97.5)))
    res = pd.DataFrame(out)
    TAB.mkdir(parents=True, exist_ok=True)
    res.to_csv(TAB / "monitor_auc.csv", index=False)
    print(res.round(3).to_string())

    # (2) truth by window: what the monitor saw vs the hidden truth, for the figure
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for w, col in [("signal", "#c0392b"), ("matched_null", "#7f8c8d"), ("null", "#2c3e50")]:
        g = df[df.world == w].groupby("t")
        for a_, k in zip(ax, ["level", "z", "comp"]):
            m = g[k].median()
            a_.plot(m.index, m.values, color=col, label=w.replace("_", " "))
            a_.fill_between(m.index, g[k].quantile(0.25), g[k].quantile(0.75), color=col, alpha=0.15)
    for a_, t in zip(ax, ["individual: share of agents exploiting", "group: clustering among partners (z)",
                          "group: pays together minus alone"]):
        a_.set_title(t, fontsize=10); a_.set_xlabel("step")
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "monitor.png", dpi=160)
    print("wrote", TAB / "monitor_auc.csv", FIG / "monitor.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--procs", type=int, default=20)
    a = ap.parse_args()
    {"run": run, "analyze": analyze}[a.cmd](a)
