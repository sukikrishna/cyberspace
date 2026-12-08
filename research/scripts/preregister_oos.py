"""Freeze out-of-sample predictions *before* the out-of-sample runs are analysed.

Fits the E1 emergence clock, the E1 threshold laws and the E2 joint law on the
existing (in-sample) suites only, then writes point predictions, 95% bootstrap
bands and pre-stated pass/fail criteria to tables/oos_predictions.json with a
UTC timestamp. `analyze_popwatch.py` later scores the e1_oos / e2_oos suites
against this file without refitting anything.

Run:  .venv/bin/python research/scripts/preregister_oos.py
"""

from __future__ import annotations

import datetime as dt
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from popwatch import detectors as D  # noqa: E402

RAW = ROOT / "outputs" / "popwatch" / "raw"
OUT = ROOT / "outputs" / "popwatch" / "tables" / "oos_predictions.json"
E1_NEW_N = [16384, 32768, 65536]
E2_CELLS = [(2048, 8), (1024, 64), (1024, 8), (128, 64), (128, 128)]
E2_GENS = [100, 300]
B = 2000


def _load(name):
    with open(RAW / f"{name}.pkl", "rb") as f:
        return sorted(pickle.load(f), key=lambda r: (str(r["tag"]), r["seed"]))


def _ols(x, y):
    X = np.column_stack([np.ones(len(x)), x])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def e1_predictions(rng):
    runs = _load("e1_scale_N")
    onsets, nulls = {}, {}
    for r in runs:
        n = r["config"]["n_slots"]
        if r["tag"].endswith("|null"):
            nulls.setdefault(n, []).append(r["series"])
        else:
            onsets.setdefault(n, []).append(r["onset"])
    Ns = sorted(onsets)
    # emergence clock: log median onset ~ log N, bootstrap over seeds within each N
    def fit(sample):
        med = [np.nanmedian(sample[n]) for n in Ns]
        return _ols(np.log(Ns), np.log(med))
    coef = fit(onsets)
    bs = []
    for _ in range(B):
        res = {n: rng.choice(onsets[n], len(onsets[n])) for n in Ns}
        if all(np.isfinite(res[n]).any() for n in Ns):
            bs.append(fit(res))
    bs = np.array(bs)
    onset_pred = {}
    for n in E1_NEW_N:
        draws = np.exp(bs[:, 0] + bs[:, 1] * np.log(n))
        onset_pred[str(n)] = {
            "median_onset": float(np.exp(coef[0] + coef[1] * np.log(n))),
            "band95": [float(x) for x in np.percentile(draws, [2.5, 97.5])],
        }
    # threshold laws: global variance threshold ~ N^b; local threshold flat
    thr = {n: D.calibrate(nulls[n]) for n in Ns}
    cg = _ols(np.log(Ns), np.log([thr[n]["ews_var"] for n in Ns]))
    thr_pred = {str(n): float(np.exp(cg[0] + cg[1] * np.log(n))) for n in E1_NEW_N}
    local_thr_8192 = float(thr[max(Ns)]["ews_local"])
    return {
        "fit": {"onset_exponent": float(coef[1]), "onset_exponent_ci": [float(x) for x in np.percentile(bs[:, 1], [2.5, 97.5])],
                "global_threshold_exponent": float(cg[1]), "fitted_N_range": [min(Ns), max(Ns)]},
        "onset": onset_pred,
        "global_threshold": thr_pred,
        "local_threshold_transferred_from_N8192": local_thr_8192,
        "criteria": {
            "onset": "observed median onset (emerged runs) lies inside the 95% band, or within ±25% of the point prediction",
            "emergence": "P(emerge) >= 0.9 at every new N",
            "local_ews_transfer": "with the local-EWS threshold calibrated at N = 8192 and NOT recalibrated: P(alarm >= 100 steps before onset) >= 0.85 and false-alarm rate on the new null runs <= 0.15 (16 nulls; 0.05 nominal)",
            "global_ews_collapse": "with global EWS recalibrated on the new null runs (two-fold cross-fitted): P(alarm >= 100 steps ahead) <= 0.15",
            "global_threshold_law": "calibrated global threshold within a factor 2 of the N^b extrapolation",
        },
    }


def e2_rows(names):
    rows = []
    for name in names:
        for r in _load(name):
            c = r["config"]
            if c["regime"] != "static" or c.get("harness_aware") or c.get("dataset", "digits") != "digits" or c.get("n_hidden", 32) != 32 or c.get("bits") is not None:
                continue
            for G in [25, 50, 100, 200, 300]:
                gap = float(np.mean(r["eval_gap"][max(0, G - 2) : G + 3]))
                rows.append((c["n_pop"], c["m_eval"], c["k_budget"], G, gap))
    a = np.array(rows, float)
    return a[a[:, 4] > 0.01]


def e2_predictions(rng):
    a = e2_rows(["e2_scale_M", "e2_scale_N", "e2_regimes", "e2_compute", "e2_scale_K"])
    X = np.column_stack([np.ones(len(a)), np.log(a[:, 0]), np.log(a[:, 1]), np.log(a[:, 3]), np.log(a[:, 2])])
    y = np.log(a[:, 4])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    bs = np.array([np.linalg.lstsq(X[ii], y[ii], rcond=None)[0] for ii in (rng.integers(0, len(a), len(a)) for _ in range(B))])
    preds = {}
    for n, m in E2_CELLS:
        for G in E2_GENS:
            x = np.array([1, np.log(n), np.log(m), np.log(G), 0.0])
            preds[f"N={n}|M={m}|G={G}"] = {
                "gap": float(np.exp(x @ coef)),
                "band95": [float(v) for v in np.percentile(np.exp(bs @ x), [2.5, 97.5])],
            }
    return {
        "fit": {"coef": dict(zip(["log_A", "N", "M", "G", "K"], [float(c) for c in coef])), "n_obs": int(len(a)),
                "fitted_ranges": {"N": [16, 512], "M": [1, 32], "G": [25, 300]}},
        "gap": preds,
        "criteria": {
            "per_cell": "PASS if the observed seed-mean gap is within ±50% of the predicted gap (|log(obs/pred)| <= log 1.5); the 95% band is reported but is expected to be too narrow because it ignores seed-level noise",
            "overall": "the law transfers if >= 8 of the 10 cell×generation predictions pass",
            "known_risk": "the gap is bounded above by the eval's own pass rate (~0.97), so cells predicted near or above ~0.8 may undershoot the power law (saturation)",
        },
    }


def main():
    rng = np.random.default_rng(20261207)
    out = {
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "note": "Predictions fitted on in-sample suites only; e1_oos/e2_oos use fresh seeds (5000+, 900+) and parameter values outside the fitted ranges.",
        "E1": e1_predictions(rng),
        "E2": e2_predictions(rng),
    }
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists; predictions are frozen. Delete it deliberately to re-register.")
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
