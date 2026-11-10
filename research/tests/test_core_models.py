"""Unit tests for core ceiling and epidemic helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from models_api_ceiling import (  # noqa: E402
    APIHabitat,
    AgentWorkload,
    intersection,
    memory_ceiling_ok,
)
from models_coupled_ecology import SimConfig, infect_p, simulate  # noqa: E402
from models_epidemic_robust import mean_field_r0, simulate_sir_heterogeneous  # noqa: E402


def test_memory_ceiling_blocks_large_state():
    h = APIHabitat("t", 8_000, 1e6, 100, 100, 0.001, 1, 0.5)
    w_ok = AgentWorkload("ok", 3_000, 1_000, 2, 0.2, 0.5)
    w_big = AgentWorkload("big", 20_000, 1_000, 2, 0.2, 0.5)
    assert memory_ceiling_ok(h, w_ok)
    assert not memory_ceiling_ok(h, w_big)


def test_intersection_requires_capability_and_ceiling():
    h = APIHabitat("hobby", 32_000, 200_000, 60, 20, 0.002, 3, 0.65)
    w = AgentWorkload("light", 12_000, 25_000, 5, 0.45, 0.50)
    r = intersection(h, w)
    assert r["under_api_ceiling"] is True
    assert r["viable_replication"] is True
    w_weak = AgentWorkload("weak", 12_000, 25_000, 5, 0.80, 0.50)
    r2 = intersection(h, w_weak)
    assert r2["capability_ok"] is False
    assert r2["viable_replication"] is False


def test_infect_p_zero_above_ceiling():
    cfg = SimConfig(under_ceiling=0.0, base_infect_p=0.05, capability=0.9, capability_floor=0.5)
    assert infect_p(cfg) == 0.0
    cfg2 = SimConfig(under_ceiling=1.0, base_infect_p=0.05, capability=0.9, capability_floor=0.5)
    assert infect_p(cfg2) > 0.0


def test_r0_zero_without_ceiling():
    assert mean_field_r0(5, 0.02, 0.1, under_ceiling=0.0) == 0.0
    assert mean_field_r0(5, 0.02, 0.1, under_ceiling=1.0) == 1.0


def test_sis_above_ceiling_does_not_grow():
    series = simulate_sir_heterogeneous(
        n_hosts=5_000, i0=10, days=80, under_ceiling=0.0, capability_gate=1.0, seed=1
    )
    assert series.max() <= 10 + 1e-6


def test_sis_under_ceiling_can_grow():
    series = simulate_sir_heterogeneous(
        n_hosts=5_000,
        i0=10,
        days=80,
        under_ceiling=1.0,
        capability_gate=1.0,
        infect_p=0.04,
        recovery=0.05,
        seed=1,
    )
    assert series.max() > 50


def test_coupled_above_ceiling_low_persistence_seed():
    cfg = SimConfig(
        days=90,
        under_ceiling=0.0,
        earn_mu=3.0,
        base_infect_p=0.02,
        eradication_intensity=0.2,
        seed=11,
        max_agents=200,
    )
    out = simulate(cfg)
    # not a statistical claim—sanity that simulation runs and returns keys
    assert "persisted" in out
    assert "final_agents" in out
    assert out["peak_hosts"] <= cfg.i0 + 1e-6 or out["compromises"] == 0
