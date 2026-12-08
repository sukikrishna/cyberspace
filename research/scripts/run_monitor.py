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
    n = {"signal": args.seeds * args.signal_mult}
    jobs = [(w, args.offset + i) for w in WORLDS for i in range(n.get(w, args.seeds))]
    with Pool(args.procs) as pool:
        out = pool.map(worker, jobs, chunksize=1)
    dest = RAW.with_name(args.out) if args.out else RAW
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        pickle.dump(out, f)
    print(f"{len(out)} monitored runs -> {dest}")


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean())


def analyze(_):
    """Compare the individual view (level) with the group view (clustering z) before onset.

    Complementarity is recorded but not evaluated here: in this world payoffs are a fixed
    function of the rule, so it takes one constant value per world and reads the incentive,
    not the behaviour.
    """
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = pickle.load(open(RAW, "rb"))
    df = pd.DataFrame([dict(world=r["world"], seed=r["seed"], onset=r["onset"], **row) for r in runs for row in r["rows"]])
    print("complementarity values per world:", df.groupby("world").comp.agg(lambda s: sorted(s.dropna().round(3).unique())).to_dict())
    sig = df[df.world == "signal"]
    onsets = sig.groupby("seed").onset.first()
    print("signal runs with onset:", int(onsets.notna().sum()), "/", len(onsets), "median onset", float(onsets.median()))
    for w in ["null", "matched_null"]:
        d = df[(df.world == w) & (df.t <= 1000)]
        print(f"{w}: clustering z median {d.z.median():.2f}, 95th pct {d.z.quantile(0.95):.2f}; share z>3 {np.mean(d.z > 3):.0%}")

    rng = np.random.default_rng(1)
    seeds = sorted(df.seed.unique())
    out = []
    for lead in [500, 300, 200, 100, 0]:
        ends = {s: int(np.floor((o - lead) / STRIDE) * STRIDE) for s, o in onsets.dropna().items() if o - lead >= WIN}
        pos = pd.concat([sig[(sig.seed == s) & (sig.t == e)] for s, e in ends.items()])
        for nw in ["null", "matched_null"]:
            nl = df[df.world == nw]
            neg = pd.concat([nl[nl.t == t] for t in ends.values()])
            res = dict(lead=lead, vs=nw, n_runs=len(pos), n_null_windows=len(neg))
            for k in ["level", "z"]:
                res[f"auc_{k}"] = auc(pos[k], neg[k])
            d = []
            for _ in range(4000):
                i = rng.integers(0, len(pos), len(pos)); j = rng.integers(0, len(neg), len(neg))
                d.append(auc(pos.z.values[i], neg.z.values[j]) - auc(pos.level.values[i], neg.level.values[j]))
            d = np.array(d)
            res.update(diff=res["auc_z"] - res["auc_level"], diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5),
                       p_one_sided=float((1 + (d <= 0).sum()) / (1 + len(d))))
            # alarms at a 5% false-alarm rate: threshold from half the control seeds, false alarms on the other half
            ns = sorted(nl.seed.unique())
            cal, hold = nl[nl.seed.isin(ns[::2])], nl[nl.seed.isin(ns[1::2])]
            tcal = cal[cal.t.isin(ends.values())]
            thold = hold[hold.t.isin(ends.values())]
            for k in ["level", "z"]:
                thr = tcal[k].quantile(0.95)
                res[f"warn_{k}"] = float(np.mean(pos[k] > thr))
                res[f"false_{k}"] = float(np.mean(thold[k] > thr))
            out.append(res)
    res = pd.DataFrame(out)
    TAB.mkdir(parents=True, exist_ok=True)
    res.to_csv(TAB / "monitor_auc.csv", index=False)
    print(res.round(3).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for w, col, lab in [("signal", "#c0392b", "exploit pays together"), ("matched_null", "#7f8c8d", "same payoffs, cannot coordinate"),
                        ("null", "#2c3e50", "exploit never pays")]:
        d = df[df.world == w].copy()
        if w == "signal":
            d = d[d.onset.notna()]
            d["t"] = d.t - d.onset
            d["t"] = (d.t / STRIDE).round() * STRIDE
        else:
            med = float(onsets.median())
            d["t"] = d.t - med
        d = d[(d.t >= -600) & (d.t <= 200)]
        g = d.groupby("t")
        for a_, k in zip(ax, ["level", "z"]):
            m = g[k].median()
            a_.plot(m.index, m.values, color=col, label=lab)
            a_.fill_between(m.index, g[k].quantile(0.25), g[k].quantile(0.75), color=col, alpha=0.15)
    ax[0].set_yscale("log")
    for a_, t in zip(ax, ["individual view: share of agents exploiting", "group view: clustering among partners (z)"]):
        a_.set_title(t, fontsize=10); a_.set_xlabel("steps relative to onset (controls: median onset)")
        a_.axvline(0, color="k", lw=0.6, ls=":")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "monitor.png", dpi=160)
    print("wrote", TAB / "monitor_auc.csv", FIG / "monitor.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--offset", type=int, default=60000)
    ap.add_argument("--signal-mult", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    {"run": run, "analyze": analyze}[a.cmd](a)
