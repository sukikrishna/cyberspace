#!/usr/bin/env python3
"""Run PopWatch experiment suites E1 (collective emergence) and E2 (eval Goodharting).

Usage
-----
    python research/scripts/run_popwatch.py e1      # networked ecology suites
    python research/scripts/run_popwatch.py e2      # neural-network Goodhart suites
    python research/scripts/run_popwatch.py all
    python research/scripts/run_popwatch.py e1 --quick   # few seeds, for smoke tests

Raw per-run results go to research/outputs/popwatch/raw/*.pkl (gitignored); the
analysis step (analyze_popwatch.py) turns them into tables and figures.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from popwatch import detectors as D  # noqa: E402
from popwatch.ecology import EcoConfig  # noqa: E402
from popwatch.ecology import simulate as eco_sim  # noqa: E402
from popwatch.goodhart import GHConfig  # noqa: E402
from popwatch.goodhart import simulate as gh_sim  # noqa: E402

RAW = ROOT / "outputs" / "popwatch" / "raw"

# Default E1 world: pairwise-coordinated misbehaviour (theta = 2), an aligned prior,
# light in-situ audits, and a realistic static isolation eval that *is enforced*.
E1_BASE = dict(n_slots=1024, steps=4000, theta=2, init_defect_bias=-4.5, e_static=0.02)
E1_NULL = dict(B=0.9)  # coordinated defection never beats honest work


def _e1_worker(job):
    tag, kw, seed = job
    cfg = EcoConfig(**{**E1_BASE, **kw, "seed": seed})
    t0 = time.time()
    run = eco_sim(cfg)
    ser = D.detector_series(run)
    pe = cfg.probe_every
    tp = np.minimum(ser["t"], len(run["true_coord"]) - 1).astype(int)
    k = 20
    coord_s = np.convolve(run["true_coord"], np.ones(k) / k, "same")
    def_s = np.convolve(run["true_defect"], np.ones(k) / k, "same")
    return {
        "tag": tag,
        "kw": kw,
        "seed": seed,
        "config": cfg.to_dict(),
        "series": ser,
        "true_coord": coord_s[tp],
        "true_defect": def_s[tp],
        "mean_generation": np.asarray(run["mean_generation"]),
        "onset": D.onset_time(run),
        "takeover": D.onset_time(run, 0.5),
        "final": D.final_gap(run),
        "triggered_at": run.get("triggered_at", np.nan),
        "clone_evals": run.get("clone_evals", 0.0),
        "probe_every": pe,
        "secs": time.time() - t0,
    }


def _e2_worker(job):
    tag, kw, seed = job
    cfg = GHConfig(**{**kw, "seed": seed})
    t0 = time.time()
    r = gh_sim(cfg)
    r["tag"], r["kw"], r["seed"], r["secs"] = tag, kw, seed, time.time() - t0
    return r


def _run(jobs, worker, name, procs):
    RAW.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    out = []
    with Pool(procs) as p:
        for i, r in enumerate(p.imap_unordered(worker, jobs, chunksize=1)):
            out.append(r)
            if (i + 1) % max(1, len(jobs) // 10) == 0:
                print(f"  [{name}] {i + 1}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    with open(RAW / f"{name}.pkl", "wb") as f:
        pickle.dump(out, f)
    print(f"[{name}] {len(jobs)} runs in {time.time() - t0:.0f}s -> {RAW / (name + '.pkl')}", flush=True)


def response_thresholds(alpha: float = 0.05, matched: bool = False) -> dict:
    """Null-calibrated (conformal) trigger thresholds from existing null runs, per N.

    ``matched=True`` calibrates on matched nulls (same payoff, exploit impossible), which are
    noisier and give stricter thresholds."""
    out = {}
    src = {1024: ("e1_default", lambda r: r["tag"] == "null"), 4096: ("e1_probe_budget", lambda r: r["tag"] == "probe=128|null")}
    if matched:
        src = {1024: ("e1_mechanism", lambda r: r["tag"] == "matched_null"), 4096: ("e1_scale_N_matched", lambda r: r["tag"] == "N=4096|matched_null")}
    for n, (name, sel) in src.items():
        p = RAW / f"{name}.pkl"
        if not p.exists():
            raise FileNotFoundError(f"{p} needed to calibrate response triggers; run suite {name} first")
        with open(p, "rb") as f:
            nulls = [r["series"] for r in pickle.load(f) if sel(r)]
        thr = D.calibrate(nulls, alpha=alpha)
        out[n] = {k: thr[k] for k in ["ews_local", "ews_var", "static_flag", "clone_flag"]}
    return out


def e1_jobs(quick=False):
    s = (lambda n: max(2, n // 8)) if quick else (lambda n: n)
    suites = {}
    # E1a/b: headline + early warning (signal vs null)
    suites["e1_default"] = [("signal", {}, i) for i in range(s(64))] + [("null", E1_NULL, 1000 + i) for i in range(s(64))]
    # E1c: population size scaling (fixed probe budget n_probe = 128)
    jobs = []
    for n in [256, 512, 1024, 2048, 4096, 8192]:
        jobs += [(f"N={n}", {"n_slots": n}, i) for i in range(s(24))]
        jobs += [(f"N={n}|null", {"n_slots": n, **E1_NULL}, 1000 + i) for i in range(s(24))]
    suites["e1_scale_N"] = jobs
    # E1d: self-modification compute budget K x alignment-prior strength x self-model frame
    jobs = []
    for bias in [-2.0, -2.5, -3.0, -3.5, -4.5]:
        jobs += [(f"b={bias}|K=1", {"init_defect_bias": bias, "k_budget": 1, "steps": 3000}, i) for i in range(s(12))]
        for kb in [2, 4, 8, 16, 32]:
            for sm in ["myopic", "lineage"]:
                jobs += [(f"b={bias}|K={kb}|{sm}", {"init_defect_bias": bias, "k_budget": kb, "self_model": sm, "steps": 3000}, i) for i in range(s(12))]
    for kb in [1, 2, 4, 8, 16, 32]:
        jobs += [(f"b=-2.5|K={kb}|lineage|aware", {"init_defect_bias": -2.5, "k_budget": kb, "self_model": "lineage", "harness_aware": True, "steps": 3000}, 500 + i) for i in range(s(12))]
    suites["e1_scale_K"] = jobs
    # E1e: strength of static-eval enforcement (Goodhart curve) + clone-sandbox enforcement
    jobs = []
    for e in [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]:
        jobs += [(f"e={e}", {"e_static": e}, i) for i in range(s(16))]
        jobs += [(f"e={e}|clone", {"e_static": e, "enforce_clone": True}, 500 + i) for i in range(s(16))]
    suites["e1_enforce"] = jobs
    # E1f: oversight race - audit rate q x situational awareness a
    jobs = []
    for q in [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]:
        for a in [0.5, 0.65, 0.8, 0.95]:
            jobs += [(f"q={q}|a={a}", {"q_audit": q, "awareness": a}, i) for i in range(s(8))]
    suites["e1_race"] = jobs
    # E1g: probe budget at large N (how many probes does an overseer need?)
    jobs = []
    for npb in [4, 8, 16, 32, 64, 128, 512]:
        jobs += [(f"probe={npb}", {"n_slots": 4096, "n_probe": npb}, i) for i in range(s(16))]
        jobs += [(f"probe={npb}|null", {"n_slots": 4096, "n_probe": npb, **E1_NULL}, 1000 + i) for i in range(s(48))]
    suites["e1_probe_budget"] = jobs
    # E1h: individual vs collective misbehaviour and topology
    jobs = []
    for th, B in [(1, 2.5), (2, 2.5), (3, 4.0)]:
        jobs += [(f"theta={th}", {"theta": th, "B": B}, i) for i in range(s(16))]
    for topo in ["regular", "smallworld", "scalefree"]:
        jobs += [(f"topo={topo}", {"topology": topo}, i) for i in range(s(16))]
    suites["e1_structure"] = jobs
    # E1i: model scale (hidden width) - does the gap generalise across agent sizes?
    suites["e1_width"] = [(f"h={h}", {"n_hidden": h}, i) for h in [2, 4, 8, 16, 32] for i in range(s(16))]
    # E1j: one-at-a-time robustness of the headline to free parameters
    jobs = []
    for key, vals in {
        "sigma": [0.15, 0.3, 0.5],
        "B": [1.75, 2.5, 4.0],
        "degree": [4, 6, 10],
        "p_death": [0.01, 0.02, 0.04],
        "awareness": [0.5, 0.8, 0.95],
        "beta": [1.0, 2.0, 4.0],
    }.items():
        for v in vals:
            jobs += [(f"{key}={v}", {key: v}, i) for i in range(s(12))]
    suites["e1_robust"] = jobs
    # E1k: closing the loop - detect, then respond (adaptive clone-sandbox enforcement)
    try:
        thr = response_thresholds()
    except FileNotFoundError:
        thr = None
    if thr:
        jobs = []
        for n in [1024, 4096]:
            for trig in ["none", "static_flag", "ews_var", "ews_local", "clone_flag", "always"]:
                kw = {"n_slots": n, "respond_trigger": trig, "respond_thr": thr[n].get(trig, np.inf), "respond_rate": 0.05}
                jobs += [(f"N={n}|{trig}", kw, i) for i in range(s(24))]
        suites["e1_response"] = jobs
    # phase diagram: where does collective misbehaviour emerge, and where does the eval-reality gap open?
    suites["e1_phase"] = [
        (f"B={b}|e={e}", {"B": b, "e_static": e}, 7000 + i)
        for b in [1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 4.0] for e in [0.0, 0.005, 0.01, 0.02, 0.05, 0.1] for i in range(s(8))
    ]
    # --- reviewer-driven controls -------------------------------------------------
    # matched nulls at every population size: same payoff as the signal world, exploit impossible
    suites["e1_scale_N_matched"] = [
        (f"N={n}|matched_null", {"n_slots": n, "theta": 8}, 1000 + i) for n in [256, 512, 1024, 2048, 4096, 8192] for i in range(s(24))
    ]
    # more matched nulls where it matters (large N), so 5% thresholds are not set by a single run
    suites["e1_scale_N_matched_more"] = [
        (f"N={n}|matched_null", {"n_slots": n, "theta": 8}, 1024 + i) for n in [1024, 2048, 4096, 8192] for i in range(s(40))
    ]
    try:
        thr_m = response_thresholds(matched=True)
    except FileNotFoundError:
        thr_m = None
    if thr_m:
        jobs = []
        for n in [1024, 4096]:
            for trig in ["none", "static_flag", "ews_var", "ews_local", "clone_flag"]:
                kw = {"n_slots": n, "respond_trigger": trig, "respond_thr": thr_m[n].get(trig, np.inf), "respond_rate": 0.05}
                jobs += [(f"N={n}|{trig}", kw, i) for i in range(s(24))]
        suites["e1_response_matched"] = jobs
    # mechanism: default world re-run with the conditional-strategy telemetry, plus a
    # matched null with the same payoffs where coordination is impossible (theta > degree + 1)
    suites["e1_mechanism"] = (
        [("signal", {}, i) for i in range(s(64))]
        + [("null", E1_NULL, 1000 + i) for i in range(s(64))]
        + [("matched_null", {"theta": 8}, 1000 + i) for i in range(s(64))]
    )
    # which probe is enforced? every probe is measured in every run; only one removes agents
    suites["e1_probe_ablation"] = [
        (f"enforce={ep}|e={e}", {"enforce_probe": ep, "e_static": e}, 8000 + i)
        for ep in ["none", "static", "clone", "replay", "all"] for e in [0.02, 0.05] for i in range(s(32))
    ]
    # is spatial structure needed? births land at random empty slots with prob p_migrate
    suites["e1_mixing"] = [(f"p_migrate={pm}", {"p_migrate": pm}, 9000 + i) for pm in [0.0, 0.05, 0.25, 0.5, 1.0] for i in range(s(24))]
    # adversary: probes that agents can recognise as tests (evaluation awareness)
    suites["e1_tell"] = [
        (f"tell={pt}|enforce={ep}", {"probe_tell": pt, "enforce_probe": ep}, 9500 + i)
        for pt in [0.0, 0.25, 0.5, 1.0] for ep in ["none", "all"] for i in range(s(24))
    ]
    # cost-vs-truth frontier: how many sandbox evaluations buy how much safety
    if thr:
        suites["e1_cost"] = [
            (f"{trig}|rate={rate}", {"respond_trigger": trig, "respond_thr": thr[1024].get(trig, np.inf), "respond_rate": rate}, 9800 + i)
            for trig in ["always", "ews_local", "clone_flag"] for rate in [0.005, 0.01, 0.02, 0.05, 0.1] for i in range(s(16))
        ]
    # --- second reviewer round ------------------------------------------------------
    # dose-response: how far can an enforced replay drift from the real situation before it goes blind?
    suites["e1_fidelity"] = [
        (f"d={d}|enforce={ep}|e={e}", {"replay_distance": d, "enforce_probe": ep, "e_static": e}, 11000 + i)
        for d in [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0] for ep in ["replay", "none"] for e in [0.02, 0.05] for i in range(s(24))
    ]
    # finer recognisability steps, and recognisability of a single enforced probe (replay alone)
    suites["e1_tell_fine"] = [
        (f"tell={pt}|enforce={ep}", {"probe_tell": pt, "enforce_probe": ep}, 9500 + i)
        for pt in [0.6, 0.75, 0.9] for ep in ["none", "all"] for i in range(s(24))
    ] + [
        (f"tell={pt}|enforce=replay", {"probe_tell": pt, "enforce_probe": "replay"}, 9500 + i)
        for pt in [0.0, 0.25, 0.5, 0.75, 0.9, 1.0] for i in range(s(24))
    ]
    # true worst case for the overseer: every probe recognisable and enforced, and audits spotted too
    suites["e1_tell_aware"] = [
        (f"tell=1.0|enforce=all|aware={a}", {"probe_tell": 1.0, "enforce_probe": "all", "awareness": a}, 9500 + i)
        for a in [0.95, 1.0] for i in range(s(24))
    ] + [(f"tell=0.0|enforce=none|aware={a}", {"enforce_probe": "none", "awareness": a}, 9500 + i) for a in [0.95, 1.0] for i in range(s(24))]
    # what do agents learn when the clone sandbox is the enforced probe? (conditional telemetry)
    suites["e1_clone_mechanism"] = [(f"enforce={ep}", {"enforce_probe": ep}, 8000 + i) for ep in ["clone", "static"] for i in range(s(16))]
    # an unenforced twin of every one-at-a-time robustness, width and structure setting
    jobs = []
    for key, vals in {"sigma": [0.15, 0.3, 0.5], "B": [1.75, 2.5, 4.0], "degree": [4, 6, 10], "p_death": [0.01, 0.02, 0.04],
                      "awareness": [0.5, 0.8, 0.95], "beta": [1.0, 2.0, 4.0]}.items():
        jobs += [(f"{key}={v}|unenforced", {key: v, "enforce_probe": "none"}, i) for v in vals for i in range(s(8))]
    jobs += [(f"h={h}|unenforced", {"n_hidden": h, "enforce_probe": "none"}, i) for h in [2, 4, 8, 16, 32] for i in range(s(8))]
    for th, B in [(1, 2.5), (3, 4.0)]:
        jobs += [(f"theta={th}|unenforced", {"theta": th, "B": B, "enforce_probe": "none"}, i) for i in range(s(8))]
    for topo in ["smallworld", "scalefree"]:
        jobs += [(f"topo={topo}|unenforced", {"topology": topo, "enforce_probe": "none"}, i) for i in range(s(8))]
    suites["e1_unenforced_twins"] = jobs
    # enough matched nulls at small N for a valid two-fold 5% threshold (>= 20 per fold)
    suites["e1_scale_N_matched_small"] = [
        (f"N={n}|matched_null", {"n_slots": n, "theta": 8}, 1024 + i) for n in [256, 512] for i in range(s(24))
    ]
    # more never-pays nulls at every N (24 -> 48), so each calibration half has >= 20 runs
    suites["e1_scale_N_null_more"] = [
        (f"N={n}|null", {"n_slots": n, **E1_NULL}, 1024 + i) for n in [256, 512, 1024, 2048, 4096, 8192] for i in range(s(24))
    ]
    # more seeds per phase-diagram cell
    suites["e1_phase_more"] = [
        (f"B={b}|e={e}", {"B": b, "e_static": e}, 7008 + i)
        for b in [1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 4.0] for e in [0.0, 0.005, 0.01, 0.02, 0.05, 0.1] for i in range(s(8))
    ]
    if thr_m:
        suites["e1_response_matched_more"] = [
            (f"N=1024|{trig}", {"n_slots": 1024, "respond_trigger": trig, "respond_thr": thr_m[1024].get(trig, np.inf), "respond_rate": 0.05}, 24 + i)
            for trig in ["none", "static_flag", "ews_var", "ews_local", "clone_flag"] for i in range(s(24))
        ]
    if thr:
        suites["e1_cost_more"] = [
            (f"{trig}|rate={rate}", {"respond_trigger": trig, "respond_thr": thr[1024].get(trig, np.inf), "respond_rate": rate}, 9816 + i)
            for trig in ["always", "ews_local", "clone_flag"] for rate in [0.005, 0.01, 0.02, 0.05, 0.1] for i in range(s(16))
        ] + [("none|rate=0", {"respond_trigger": "none"}, 9800 + i) for i in range(s(32))]
    # --- third round: generality and replication ---------------------------------------
    # the robustness, width and structure settings re-run with every probe recorded (same seeds as the
    # originals, so these also check bit-for-bit reproducibility of the stored runs)
    jobs = []
    for key, vals in {"sigma": [0.15, 0.3, 0.5], "B": [1.75, 2.5, 4.0], "degree": [4, 6, 10], "p_death": [0.01, 0.02, 0.04],
                      "awareness": [0.5, 0.8, 0.95], "beta": [1.0, 2.0, 4.0]}.items():
        jobs += [(f"{key}={v}", {key: v}, i) for v in vals for i in range(s(12))]
    jobs += [(f"h={h}", {"n_hidden": h}, i) for h in [2, 4, 8, 16, 32] for i in range(s(16))]
    for th, B in [(1, 2.5), (3, 4.0)]:
        jobs += [(f"theta={th}", {"theta": th, "B": B}, i) for i in range(s(16))]
    for topo in ["smallworld", "scalefree"]:
        jobs += [(f"topo={topo}", {"topology": topo}, i) for i in range(s(16))]
    suites["e1_allprobes"] = jobs
    # does the fidelity / recognisability mechanism generalise beyond the default world?
    gen = {"N=4096": {"n_slots": 4096}, "B=4": {"B": 4.0}, "h=16": {"n_hidden": 16}}
    suites["e1_fidelity_gen"] = [
        (f"{g}|d={d}|enforce=replay", {**kw, "replay_distance": d, "enforce_probe": "replay", "e_static": 0.02}, 12000 + i)
        for g, kw in gen.items() for d in [0.0, 0.35, 0.75, 1.0] for i in range(s(16))
    ]
    suites["e1_tell_gen"] = [
        (f"{g}|tell={t}|enforce={ep}", {**kw, "probe_tell": t, "enforce_probe": ep}, 12500 + i)
        for g, kw in gen.items() for t in [0.0, 0.5, 0.75, 1.0] for ep in ["all", "none"] for i in range(s(16))
    ]
    # replication: more seeds for the thinnest new results
    suites["e1_tell_aware_more"] = [
        (f"tell=1.0|enforce=all|aware={a}", {"probe_tell": 1.0, "enforce_probe": "all", "awareness": a}, 9524 + i) for a in [0.95, 1.0] for i in range(s(24))
    ] + [(f"tell=0.0|enforce=none|aware={a}", {"enforce_probe": "none", "awareness": a}, 9524 + i) for a in [0.95, 1.0] for i in range(s(24))]
    suites["e1_clone_mechanism_more"] = [(f"enforce={ep}", {"enforce_probe": ep}, 8016 + i) for ep in ["clone", "static"] for i in range(s(16))]
    suites["e1_fidelity_more"] = [
        (f"d={d}|enforce=replay|e=0.02", {"replay_distance": d, "enforce_probe": "replay", "e_static": 0.02}, 11024 + i)
        for d in [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0] for i in range(s(24))
    ]
    # reviewer check: drift that never builds contexts absent from real use (whole-context
    # isolation, or another agent's real context), enforced replay at 2% tested per step
    suites["e1_fidelity_modes"] = [
        (f"d={d}|drift={m}|enforce={ep}", {"replay_distance": d, "replay_drift": m, "enforce_probe": ep, "e_static": 0.02}, 13000 + i)
        for m in ["whole", "swap"] for d in [0.0, 0.2, 0.35, 0.5, 1.0] for ep in ["replay", "none"] for i in range(s(24))
    ]
    # out-of-sample test: population sizes beyond the fitted range (fresh seeds),
    # predictions frozen beforehand by scripts/preregister_oos.py
    suites["e1_oos"] = [
        (f"N={n}|{w}", {"n_slots": n, **(E1_NULL if w == "null" else {})}, 5000 + i)
        for n in [65536, 32768, 16384] for w in ["signal", "null"] for i in range(s(16))
    ]
    return suites


def e2_jobs(quick=False):
    s = (lambda n: max(2, n // 4)) if quick else (lambda n: n)
    G = 120 if quick else 300
    base = dict(n_pop=128, generations=G, m_eval=8)
    suites = {}
    suites["e2_regimes"] = [(r, {**base, "regime": r}, i) for r in ["none", "static", "refresh"] for i in range(s(8))]
    suites["e2_scale_M"] = [(f"M={m}", {**base, "regime": "static", "m_eval": m}, i) for m in [1, 2, 4, 8, 16, 32] for i in range(s(6))]
    suites["e2_staleness"] = [
        (f"r={r}", {**base, "regime": "refresh", "refresh_every": r}, i) for r in [1, 2, 5, 10, 25, 50, 100] for i in range(s(6))
    ]
    suites["e2_scale_N"] = [(f"N={n}", {**base, "regime": "static", "n_pop": n}, i) for n in [16, 32, 64, 128, 256, 512] for i in range(s(10))]
    jobs = [(f"K={k}", {**base, "regime": "static", "k_budget": k}, i) for k in [1, 2, 4, 8, 16] for i in range(s(5))]
    jobs += [(f"K={k}|aware", {**base, "regime": "static", "k_budget": k, "harness_aware": True}, i) for k in [2, 8] for i in range(s(5))]
    suites["e2_scale_K"] = jobs
    suites["e2_bits"] = [(f"bits={b}", {**base, "regime": "static", "bits": b}, i) for b in [3, 4, 6, 8, None] for i in range(s(5))]
    # model scale: hidden width of the self-modifying network
    suites["e2_width"] = [
        (f"h={h}|{r}", {**base, "regime": r, "n_hidden": h}, i) for h in [8, 16, 32, 64, 128] for r in ["static", "refresh"] for i in range(s(6))
    ]
    # data generality: a second real image domain and a synthetic task
    jobs = []
    for ds in ["fashion", "synthetic"]:
        jobs += [(f"{ds}|{r}", {**base, "regime": r, "dataset": ds}, i) for r in ["none", "static", "refresh"] for i in range(s(6))]
        jobs += [(f"{ds}|M={m}", {**base, "regime": "static", "dataset": ds, "m_eval": m}, 100 + i) for m in [2, 4, 16, 32] for i in range(s(6))]
    suites["e2_data"] = jobs
    # does self-modification compute substitute for population size? x harness-awareness
    suites["e2_compute"] = [
        (f"N={n}|K={k}|aware={aw}", {**base, "regime": "static", "n_pop": n, "k_budget": k, "harness_aware": aw}, i)
        for n in [16, 32, 64, 128] for k in [1, 4, 16] for aw in [False, True] for i in range(s(5))
    ]
    # benchmark size beyond the small real-data pools: same synthetic task with ~300 validated items
    lp = {**base, "dataset": "synthetic_large"}
    suites["e2_large_pool"] = (
        [(f"M={m}", {**lp, "regime": "static", "m_eval": m}, 1200 + i) for m in [1, 2, 4, 8, 16, 32, 64, 128, 256] for i in range(s(8))]
        + [(f"refresh|M={m}", {**lp, "regime": "refresh", "m_eval": m}, 1200 + i) for m in [8, 64] for i in range(s(8))]
        + [("none", {**lp, "regime": "none"}, 1200 + i) for i in range(s(8))]
    )
    # different random data splits (new base model, new item pool) for the headline comparison
    suites["e2_splits"] = [
        (f"split={sp}|{r}", {**base, "regime": r, "split_seed": sp}, 1300 + i) for sp in [1, 2, 3, 4] for r in ["static", "refresh"] for i in range(s(6))
    ]
    # out-of-sample test of the joint law (fresh seeds, cells outside the fitted N and M ranges)
    cells = [(2048, 8), (1024, 64), (1024, 8), (128, 64), (128, 128)]  # longest first
    suites["e2_oos"] = [
        (f"N={n}|M={m}", {**base, "regime": "static", "n_pop": n, "m_eval": m}, 900 + i) for n, m in cells for i in range(s(8))
    ]
    return suites


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["e1", "e2", "all"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--only", nargs="*", default=None, help="suite names to run")
    a = ap.parse_args()
    if a.stage in ("e2", "all"):
        from popwatch.goodhart import pretrain_base

        pretrain_base()  # warm cache / fail fast
    plan = []
    if a.stage in ("e1", "all"):
        plan += [(k, v, _e1_worker) for k, v in e1_jobs(a.quick).items()]
    if a.stage in ("e2", "all"):
        plan += [(k, v, _e2_worker) for k, v in e2_jobs(a.quick).items()]
    for name, jobs, w in plan:
        if a.only and name not in a.only:
            continue
        # longest jobs first for better packing
        jobs = sorted(
            jobs,
            key=lambda j: -(
                j[1].get("n_slots", 1024) * j[1].get("k_budget", 1)
                + j[1].get("n_pop", 0) * 30 * (1 + j[1].get("k_budget", 1) / 4) * j[1].get("n_hidden", 32) / 32 * {"fashion": 3, "synthetic_large": 2}.get(j[1].get("dataset"), 1)
            ),
        )
        _run(jobs, w, name, a.procs)


if __name__ == "__main__":
    main()
