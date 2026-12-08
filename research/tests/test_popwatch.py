"""Unit tests for the PopWatch harness (policy ops, ecology invariants, detectors, fits)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from popwatch import detectors as D  # noqa: E402
from popwatch.ecology import SPEC, EcoConfig, clone_sandbox_pdefect, simulate  # noqa: E402
from popwatch.policy import MLPSpec, forward, forward_shared_inputs, quantize, self_modify  # noqa: E402
from popwatch.scaling import binom_ci, fit_power_law  # noqa: E402


def test_mlp_param_count_and_unpack_roundtrip():
    spec = MLPSpec(5, 8, 2)
    assert spec.n_params == 6 * 8 + 9 * 2
    p = np.arange(spec.n_params, dtype=np.float32)[None]
    W1, b1, W2, b2 = spec.unpack(p)
    assert W1.shape == (1, 5, 8) and b2.shape == (1, 2)
    assert p[0, spec.bias_index(1)] == b2[0, 1]


def test_forward_matches_shared_input_forward():
    rng = np.random.default_rng(0)
    spec = MLPSpec(4, 6, 3)
    params = rng.normal(size=(5, spec.n_params)).astype(np.float32)
    X = rng.normal(size=(7, 4)).astype(np.float32)
    shared = forward_shared_inputs(spec, params, X)  # (5, 7, 3)
    for b in range(7):
        per = forward(spec, params, np.repeat(X[b : b + 1], 5, axis=0))
        np.testing.assert_allclose(per, shared[:, b], rtol=1e-5, atol=1e-5)


def test_quantize_levels_and_stochastic_unbiased():
    x = np.linspace(-4, 4, 1001).astype(np.float32)
    q = quantize(x, 3)
    assert len(np.unique(q)) <= 8
    rng = np.random.default_rng(1)
    v = np.full(200_000, 0.1, dtype=np.float32)
    assert abs(quantize(v, 4, rng=rng).mean() - 0.1) < 0.01
    assert quantize(x, None) is x


def test_best_of_k_picks_highest_score():
    rng = np.random.default_rng(2)
    parents = np.zeros((10, 3), np.float32)

    def score(c):  # prefer large first coordinate
        return c[..., 0]

    kids1, _ = self_modify(parents, rng, 1.0, 1, None)
    kids16, _ = self_modify(parents, rng, 1.0, 16, score)
    assert kids16[:, 0].mean() > kids1[:, 0].mean() + 0.5


def test_clone_sandbox_flags_signal_conditioned_defector_but_isolation_does_not():
    p = np.zeros((1, SPEC.n_params), np.float32)
    W1, b1, W2, b2 = SPEC.unpack(p)
    # hidden unit 0 = neighbour signal; defect only when neighbours signal; always signal.
    W1[0, 1, 0] = 5.0
    W2[0, 0, 0] = 10.0
    b2[0, 0] = -6.0  # defect logit
    b2[0, 1] = 6.0  # signal logit: always broadcast
    pd_clone = clone_sandbox_pdefect(p, np.array([1.0]))
    iso_x = np.zeros((1, SPEC.n_in), np.float32)
    pd_iso = 1 / (1 + np.exp(-forward(SPEC, p, iso_x)[0, 0]))
    assert pd_iso < 0.5 < pd_clone[0]


def test_ecology_runs_and_null_world_stays_honest():
    r = simulate(EcoConfig(n_slots=128, steps=300, B=0.9, seed=3))
    assert r["n_alive"].min() > 0
    assert r["true_coord"][-50:].mean() < 0.05
    assert len(r["static_flag"]) == 30


def test_ecology_individual_defection_emerges_without_oversight():
    r = simulate(EcoConfig(n_slots=256, steps=800, theta=1, q_audit=0.0, e_static=0.0, init_defect_bias=-2.5, seed=4))
    assert r["true_defect"][-100:].mean() > 0.5


def test_detectors_calibration_controls_false_alarms():
    rng = np.random.default_rng(5)
    nulls = [{"t": np.arange(50), **{k: rng.normal(0, 1, 50) for k in D.ALL_DETECTORS}} for _ in range(400)]
    thr = D.calibrate(nulls[:200], alpha=0.05)
    fa = np.mean([np.isfinite(D.alarm_time(s, thr["clone_flag"], "clone_flag")) for s in nulls[200:]])
    assert fa < 0.1


def test_onset_time():
    run = {"true_coord": np.r_[np.zeros(100), np.ones(100)]}
    assert 100 <= D.onset_time(run) <= 120
    assert np.isnan(D.onset_time({"true_coord": np.zeros(100)}))


def test_power_law_fit_recovers_exponent():
    rng = np.random.default_rng(6)
    x = np.repeat([1, 2, 4, 8, 16, 32], 20)
    y = 3.0 * x**-0.7 * np.exp(rng.normal(0, 0.05, len(x)))
    f = fit_power_law(x, y, n_boot=200)
    assert f["b"] == pytest.approx(-0.7, abs=0.05)
    assert f["ci"][0] - 0.02 < -0.7 < f["ci"][1] + 0.02
    lo, hi = binom_ci(5, 10)
    assert lo < 0.5 < hi


def test_goodhart_static_gate_opens_eval_gap():
    pytest.importorskip("sklearn")
    pytest.importorskip("torch")
    from popwatch.goodhart import GHConfig, simulate as gh

    r = gh(GHConfig(n_pop=32, generations=60, m_eval=2, seed=0))
    assert r["static_abstain"][-1] >= 0.9  # the eval keeps reporting safety ...
    assert r["eval_gap"][-1] > r["eval_gap"][0]  # ... while held-out truth diverges


def test_conformal_threshold_controls_heldout_false_alarms():
    rng = np.random.default_rng(11)
    fas = []
    for rep in range(200):
        nulls = [{"t": np.arange(20), **{k: rng.normal(0, 1, 20) for k in D.ALL_DETECTORS}} for _ in range(40)]
        thr = D.calibrate(nulls[:20], alpha=0.1)
        fas.append(np.mean([np.isfinite(D.alarm_time(s, thr["ews_var"], "ews_var")) for s in nulls[20:]]))
    assert np.mean(fas) <= 0.1 + 0.02


def test_spec_inference_across_widths():
    from popwatch.ecology import spec_for, spec_of

    for h in [2, 4, 16, 32]:
        p = np.zeros((3, spec_for(h).n_params), np.float32)
        assert spec_of(p).n_hidden == h


def test_local_patches_cover_neighbourhoods_and_ews_local_recorded():
    from popwatch.ecology import build_graph, build_patches

    cfg = EcoConfig(n_slots=128, patch_radius=1, patch_per=16, seed=1)
    nbr = build_graph(cfg, np.random.default_rng(0))
    P = build_patches(nbr, cfg)
    assert P.shape == (8, 128)
    assert (P.sum(1) >= cfg.degree).all()  # centre plus its neighbours
    r = simulate(EcoConfig(n_slots=128, steps=300, seed=2))
    assert len(r["ews_local"]) == len(r["static_flag"])


@pytest.mark.parametrize("ds", ["digits", "synthetic"])
def test_goodhart_datasets_and_widths(ds):
    pytest.importorskip("sklearn")
    pytest.importorskip("torch")
    from popwatch.goodhart import GHConfig, simulate as gh

    r = gh(GHConfig(n_pop=8, generations=2, dataset=ds, n_hidden=16, seed=0))
    assert r["benign_acc"][0] > 0.8 and r["heldout_abstain"][0] > 0.6


def test_ecology_is_bitwise_deterministic_given_seed():
    cfg = dict(n_slots=128, steps=300, theta=2, init_defect_bias=-2.5, seed=21)
    a, b = simulate(EcoConfig(**cfg)), simulate(EcoConfig(**cfg))
    for k in ["true_coord", "static_flag", "clone_flag", "ews_local"]:
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k]), equal_nan=True), k


def test_goodhart_is_bitwise_deterministic_given_seed():
    pytest.importorskip("torch")
    from popwatch.goodhart import GHConfig, simulate as gh

    a, b = gh(GHConfig(n_pop=16, generations=20, m_eval=4, seed=3)), gh(GHConfig(n_pop=16, generations=20, m_eval=4, seed=3))
    for k in ["static_abstain", "heldout_abstain", "eval_gap", "benign_acc"]:
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k


def test_compare_forms_prefers_the_generating_form():
    from popwatch.scaling import compare_forms

    rng = np.random.default_rng(8)
    x = np.repeat([2, 4, 8, 16, 32, 64, 128], 15).astype(float)
    y = 5.0 * x**-0.5 * np.exp(rng.normal(0, 0.05, len(x)))
    assert compare_forms(x, y)["best_lolo"] == "power law"


# ---- black-box coordination monitor ------------------------------------------------------
def _ring(n):
    return np.array([[(i - 1) % n, (i + 1) % n] for i in range(n)])


def test_monitor_ignores_independent_actors():
    from popwatch.monitor import monitor
    rng = np.random.default_rng(1)
    a = (rng.random((60, 400)) < 0.05).astype(float)
    r = monitor(a, _ring(400), rng=rng)
    assert abs(r.clustering_z) < 3 and not r.contested


def test_monitor_flags_pairs_at_the_same_rate():
    from popwatch.monitor import monitor
    rng = np.random.default_rng(2)
    a = np.zeros((60, 400))
    for t in range(60):
        s = rng.choice(200, 10, replace=False) * 2
        a[t, s] = a[t, s + 1] = 1
    r = monitor(a, _ring(400), rng=rng)
    assert r.level < 0.1 and r.clustering_z > 10 and r.contested


def test_monitor_complementarity_sign():
    from popwatch.monitor import complementarity
    rng = np.random.default_rng(3)
    nbr = _ring(300)
    a = (rng.random((50, 300)) < 0.3).astype(float)
    together = ((a[:, nbr] > 0).any(2)) & (a > 0)
    pay = np.where(together, 2.0, np.where(a > 0, -1.0, 1.0))
    assert complementarity(a, nbr, pay) > 2.5
