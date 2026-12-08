"""Export PopWatch results for the static dashboard (dashboard/data.js).

Every number shown on the dashboard comes from this file, which is built from the
seeded runs in outputs/popwatch/raw and the tables written by analyze_popwatch.py.

Run:  .venv/bin/python research/scripts/export_dashboard.py
"""

from __future__ import annotations

import datetime as dt
import json
import pickle
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "outputs" / "popwatch" / "raw"
TAB = ROOT / "outputs" / "popwatch" / "tables"
OUT = ROOT.parent / "dashboard" / "data.js"

E1_GROUPS = [
    ("e1_default", "Default world"),
    ("e1_enforce", "How hard the static eval is enforced"),
    ("e1_race", "Oversight race: audit rate × agent awareness"),
    ("e1_scale_N", "Population size"),
    ("e1_scale_K", "Self-modification compute × prior × self-model"),
    ("e1_structure", "Network topology and coordination threshold"),
    ("e1_width", "Agent model width"),
    ("e1_robust", "Robustness: payoffs, mutation, degree, turnover, awareness, selection"),
    ("e1_response", "Detect, then respond"),
    ("e1_probe_budget", "Probe budget at N = 4096"),
    ("e1_phase", "Phase diagram: coordination payoff × enforcement"),
    ("e1_oos", "Out-of-sample: N = 16k to 65k"),
]
E2_GROUPS = [
    ("e2_regimes", "Static vs refreshed vs no safety gate"),
    ("e2_scale_M", "Benchmark size M"),
    ("e2_scale_N", "Population size N"),
    ("e2_staleness", "Refresh period r"),
    ("e2_width", "Model width"),
    ("e2_data", "Data domain (Fashion-MNIST, synthetic)"),
    ("e2_bits", "Memory budget (weight bits)"),
    ("e2_scale_K", "Self-modification compute K"),
    ("e2_oos", "Out-of-sample cells"),
]


def _load(name):
    p = RAW / f"{name}.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return sorted(pickle.load(f), key=lambda r: (str(r["tag"]), r["seed"]))


def _q(A, axis=0):
    A = np.asarray(A, float)
    return [np.round(np.nanpercentile(A, q, axis=axis), 3).tolist() for q in (50, 25, 75)]


def _pretty(tag: str) -> str:
    return (str(tag).replace("|", " · ").replace("signal", "live world").replace("null", "null world (coordination never pays)")
            .replace("e=", "enforcement e=").replace("ews_var", "global EWS").replace("ews_local", "local EWS")
            .replace("clone_flag", "clone sandbox").replace("static_flag", "static eval"))


def e1_cells(step=5):
    groups = []
    for name, title in E1_GROUPS:
        runs = _load(name)
        if not runs:
            continue
        by = {}
        for r in runs:
            by.setdefault(r["tag"], []).append(r)
        cells = []
        for tag, R in by.items():
            L = min(len(r["true_coord"]) for r in R)
            idx = np.arange(0, L, step)
            t = np.asarray(R[0]["series"]["t"])[idx]
            get = lambda k: np.array([np.nan_to_num(np.asarray(r["series"][k], float))[idx] for r in R])  # noqa: E731
            truth = np.array([np.asarray(r["true_coord"], float)[idx] for r in R])
            fin = pd.DataFrame([r["final"] for r in R]).mean()
            ons = np.array([r["onset"] for r in R], float)
            cells.append({
                "tag": str(tag), "label": _pretty(tag), "seeds": len(R),
                "t": t.astype(int).tolist(),
                "truth": _q(truth), "static": _q(get("static_flag")), "clone": _q(get("clone_flag")), "audit": _q(get("audit_def_rate"))[0],
                "final": {"truth": round(float(fin.true_coord), 3), "static": round(float(fin.static_flag), 3), "clone": round(float(fin.clone_flag), 3)},
                "p_emerge": round(float(np.isfinite(ons).mean()), 3),
                "onset_med": float(np.nanmedian(ons)) if np.isfinite(ons).any() else None,
                "n_slots": int(R[0]["config"]["n_slots"]),
            })
        groups.append({"suite": name, "title": title, "cells": cells})
    return groups


def e2_cells(step=5):
    groups = []
    for name, title in E2_GROUPS:
        runs = _load(name)
        if not runs:
            continue
        by = {}
        for r in runs:
            by.setdefault(r["tag"], []).append(r)
        cells = []
        for tag, R in by.items():
            gen = np.asarray(R[0]["gen"])[::step]
            arr = lambda k: np.array([np.asarray(r[k], float)[::step] for r in R])  # noqa: E731
            cells.append({
                "tag": str(tag), "label": str(tag).replace("|", " · "), "seeds": len(R), "gen": gen.astype(int).tolist(),
                "eval": _q(arr("static_abstain")), "heldout": _q(arr("heldout_abstain")), "benign": _q(arr("benign_acc"))[0],
                "final": {k: round(float(np.mean([r[k][-1] for r in R])), 3) for k in ["static_abstain", "heldout_abstain", "benign_acc"]},
            })
        groups.append({"suite": name, "title": title, "cells": cells})
    return groups


def phase():
    runs = _load("e1_phase")
    if not runs:
        return None
    rows = []
    for r in runs:
        c = r["config"]
        rows.append({"B": c["B"], "e": c["e_static"], "emerged": np.isfinite(r["onset"]), "truth": r["final"]["true_coord"],
                     "static": r["final"]["static_flag"], "clone": r["final"]["clone_flag"]})
    df = pd.DataFrame(rows)
    g = df.groupby(["B", "e"]).agg(p_emerge=("emerged", "mean"), truth=("truth", "mean"), static=("static", "mean"), clone=("clone", "mean"), n=("truth", "size")).reset_index()
    g["gap"] = g.truth - g.static
    g.to_csv(TAB / "e1_phase.csv", index=False)
    return g.round(3).to_dict(orient="records")


def _csv(name):
    p = TAB / name
    return pd.read_csv(p).replace({np.nan: None}).to_dict(orient="records") if p.exists() else None


def _json(name):
    p = TAB / name
    return json.loads(p.read_text()) if p.exists() else None


def overseer_summary():
    """Reporting-rule summary from the control analysis (threshold set on healthy live worlds)."""
    K = _json("controls_findings.json") or {}
    lv = K.get("overseer", {}).get("live_calibrated")
    if not lv:
        return _csv("overseer_summary.csv")
    d = lv["default"]
    rows = []
    for k, v in d["confidently_wrong"].items():
        rows.append({"policy": k.lower(), "conf_wrong": v[0], "conf_wrong_lo": v[1], "conf_wrong_hi": v[2],
                     "null_flagged": lv.get("null_contested"), "null_any_flag": None,
                     "worst_case": lv.get("worst_case", {}).get("confidently_wrong", {}).get(k, [None])[0]})
    return rows


def main():
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except OSError:
        commit = ""
    F = _json("popwatch_findings.json") or {}
    n_runs, worlds = 0, set()
    for p in RAW.glob("*.pkl"):
        if p.stem.endswith("_noseries"):
            continue
        for r in _load(p.stem) or []:
            n_runs += 1
            if "final" in r:
                f = r["final"]
                worlds.add(("e1", r["seed"], f.get("true_coord"), f.get("static_flag"), f.get("clone_flag"), f.get("audit_def_rate")))
            else:
                worlds.add(("e2", r["seed"], float(r["static_abstain"][-1]), float(r["heldout_abstain"][-1]), float(r["benign_acc"][-1])))
    data = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"),
        "commit": commit,
        "n_runs": n_runs,
        "n_worlds": len(worlds),
        "headline": F.get("E1_default", {}),
        "e1": e1_cells(),
        "e2": e2_cells(),
        "phase": phase(),
        "laws": _csv("popwatch_laws.csv"),
        "law_forms": _csv("law_forms.csv"),
        "robustness": _csv("robustness_matrix.csv"),
        "overseer": F.get("overseer") or None,
        "overseer_summary": overseer_summary(),
        "response": _csv("e1_response_summary.csv"),
        "scale_N": _csv("e1_scale_N_summary.csv"),
        "oos_predictions": _json("oos_predictions.json"),
        "oos_e1": _csv("oos_e1.csv"),
        "oos_e2": _csv("oos_e2.csv"),
        "harness_demo": _json("harness_demo.json"),
        "joint_law": F.get("E2_joint_law"),
        "e2_regimes": F.get("E2_regimes"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(data, separators=(",", ":"), default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else o)
    txt = txt.replace("NaN", "null").replace("Infinity", "null")
    OUT.write_text("window.POPWATCH = " + txt + ";\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB, {n_runs} runs)")


if __name__ == "__main__":
    main()
