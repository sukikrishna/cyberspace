"""API / memory / compute-access ceiling — analogue of weak IoT size ceiling.

Instead of RAM on TV boxes, we model agent constraints typical of API-based systems:
  - context window (memory)
  - tokens-per-minute / requests-per-minute (compute throughput)
  - daily USD budget (energy / paid compute)
  - max concurrent instances (parallelism ceiling)

Invasion via the API path is plausible when capability demand fits under these ceilings.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
PROC = ROOT / "data" / "processed"
RNG = np.random.default_rng(42)


@dataclass
class APIHabitat:
    name: str
    context_tokens: int
    tokens_per_minute: int
    requests_per_minute: int
    daily_usd_budget: float
    usd_per_1k_tokens: float
    max_concurrent_instances: int
    # fraction of context usable for "weights/tools/state" vs chat overhead
    usable_context_fraction: float = 0.7


# Reference habitats approximating real deployment regimes
HABITATS = [
    APIHabitat("free_tier_api", 8_000, 40_000, 3, 1.0, 0.002, 1, 0.5),
    APIHabitat("hobby_api", 32_000, 200_000, 60, 20.0, 0.002, 3, 0.65),
    APIHabitat("startup_api", 128_000, 2_000_000, 500, 500.0, 0.0015, 25, 0.7),
    APIHabitat("stolen_key_burst", 128_000, 5_000_000, 2000, 5000.0, 0.0015, 100, 0.75),
    APIHabitat("local_small_model", 8_192, 60_000, 1000, 0.0, 0.0, 4, 0.8),  # $0 marginal, RAM-like
]


@dataclass
class AgentWorkload:
    name: str
    # tokens of state/scaffold that must reside in context ("memory footprint")
    state_tokens: int
    # tokens consumed per replication / work cycle
    tokens_per_cycle: int
    # cycles needed to spawn a viable child
    cycles_to_spawn: int
    # minimum capability score in [0,1] required for reliable spawn
    capability_floor: float
    # capability this agent actually has
    capability: float


WORKLOADS = [
    AgentWorkload("prompt_only_bot", 2_000, 5_000, 3, 0.25, 0.30),
    AgentWorkload("tool_agent_light", 12_000, 25_000, 5, 0.45, 0.50),
    AgentWorkload("tool_agent_heavy", 40_000, 80_000, 8, 0.60, 0.65),
    AgentWorkload("weight_payload_small", 80_000, 120_000, 10, 0.55, 0.58),
    AgentWorkload("weight_payload_medium", 200_000, 250_000, 12, 0.70, 0.72),
    AgentWorkload("frontier_editor_wsp", 100_000, 300_000, 6, 0.80, 0.85),
]


def memory_ceiling_ok(h: APIHabitat, w: AgentWorkload) -> bool:
    usable = int(h.context_tokens * h.usable_context_fraction)
    return w.state_tokens <= usable


def throughput_ceiling_ok(h: APIHabitat, w: AgentWorkload, max_hours_per_spawn: float = 24.0) -> bool:
    # time to gather tokens_per_cycle * cycles, limited by TPM and RPM
    tokens_needed = w.tokens_per_cycle * w.cycles_to_spawn
    minutes_by_tpm = tokens_needed / max(h.tokens_per_minute, 1)
    # assume ~1 request per cycle
    minutes_by_rpm = w.cycles_to_spawn / max(h.requests_per_minute, 1e-9)
    minutes = max(minutes_by_tpm, minutes_by_rpm)
    return minutes <= max_hours_per_spawn * 60


def budget_ceiling_ok(h: APIHabitat, w: AgentWorkload) -> bool:
    if h.usd_per_1k_tokens <= 0:
        return True  # local / sunk-cost compute
    tokens_needed = w.tokens_per_cycle * w.cycles_to_spawn
    cost = (tokens_needed / 1000.0) * h.usd_per_1k_tokens
    return cost <= h.daily_usd_budget


def capability_ok(w: AgentWorkload) -> bool:
    return w.capability >= w.capability_floor


def intersection(h: APIHabitat, w: AgentWorkload) -> dict:
    mem = memory_ceiling_ok(h, w)
    thr = throughput_ceiling_ok(h, w)
    bud = budget_ceiling_ok(h, w)
    cap = capability_ok(w)
    under_ceiling = mem and thr and bud
    viable = under_ceiling and cap
    tokens_needed = w.tokens_per_cycle * w.cycles_to_spawn
    cost = (tokens_needed / 1000.0) * h.usd_per_1k_tokens if h.usd_per_1k_tokens > 0 else 0.0
    usable = int(h.context_tokens * h.usable_context_fraction)
    return {
        "habitat": h.name,
        "workload": w.name,
        "memory_ok": mem,
        "throughput_ok": thr,
        "budget_ok": bud,
        "capability_ok": cap,
        "under_api_ceiling": under_ceiling,
        "viable_replication": viable,
        "usable_context": usable,
        "state_tokens": w.state_tokens,
        "memory_slack": usable - w.state_tokens,
        "spawn_cost_usd": round(cost, 4),
        "capability": w.capability,
        "capability_floor": w.capability_floor,
        "capability_slack": round(w.capability - w.capability_floor, 4),
        "max_concurrent": h.max_concurrent_instances,
    }


def build_intersection_table() -> pd.DataFrame:
    rows = [intersection(h, w) for h in HABITATS for w in WORKLOADS]
    return pd.DataFrame(rows)


def monte_carlo_ceiling_uncertainty(n: int = 5000) -> pd.DataFrame:
    """Robustness: randomize habitat + workload params; estimate P(viable)."""
    rows = []
    for i in range(n):
        # sample around hobby/startup regimes (most relevant for API agents)
        context = int(RNG.choice([8e3, 16e3, 32e3, 64e3, 128e3, 200e3]))
        tpm = float(RNG.lognormal(mean=12.0, sigma=1.2))  # ~broad TPM
        rpm = float(RNG.lognormal(mean=3.5, sigma=1.0))
        budget = float(RNG.lognormal(mean=3.0, sigma=1.5))  # dollars/day
        price = float(RNG.uniform(0.0005, 0.01))
        concurrent = int(RNG.integers(1, 50))
        usable_frac = float(RNG.uniform(0.5, 0.85))

        state = int(RNG.lognormal(mean=9.5, sigma=1.0))  # state tokens
        tokens_cycle = int(RNG.lognormal(mean=10.0, sigma=0.8))
        cycles = int(RNG.integers(2, 15))
        floor = float(RNG.uniform(0.3, 0.85))
        # capability correlated with state/complexity but noisy
        cap = float(np.clip(0.2 + 0.5 * (np.log1p(state) / 12) + RNG.normal(0, 0.12), 0, 1))

        h = APIHabitat(
            name="sampled",
            context_tokens=context,
            tokens_per_minute=max(int(tpm), 100),
            requests_per_minute=max(int(rpm), 1),
            daily_usd_budget=budget,
            usd_per_1k_tokens=price,
            max_concurrent_instances=concurrent,
            usable_context_fraction=usable_frac,
        )
        w = AgentWorkload(
            name="sampled",
            state_tokens=state,
            tokens_per_cycle=tokens_cycle,
            cycles_to_spawn=cycles,
            capability_floor=floor,
            capability=cap,
        )
        res = intersection(h, w)
        # binding constraint
        fails = []
        if not res["memory_ok"]:
            fails.append("memory")
        if not res["throughput_ok"]:
            fails.append("throughput")
        if not res["budget_ok"]:
            fails.append("budget")
        if not res["capability_ok"]:
            fails.append("capability")
        res["binding_constraints"] = "|".join(fails) if fails else "none"
        res["draw"] = i
        rows.append(res)
    return pd.DataFrame(rows)


def capability_vs_ceiling_frontier(n_cap: int = 40, n_mem: int = 40) -> pd.DataFrame:
    """Grid: capability vs memory footprint under fixed hobby_api habitat."""
    h = next(x for x in HABITATS if x.name == "hobby_api")
    caps = np.linspace(0.2, 0.95, n_cap)
    states = np.geomspace(1_000, 100_000, n_mem)
    rows = []
    for cap in caps:
        for state in states:
            w = AgentWorkload(
                name="grid",
                state_tokens=int(state),
                tokens_per_cycle=20_000,
                cycles_to_spawn=5,
                capability_floor=0.5,
                capability=float(cap),
            )
            r = intersection(h, w)
            rows.append(
                {
                    "capability": cap,
                    "state_tokens": int(state),
                    "viable": r["viable_replication"],
                    "under_ceiling": r["under_api_ceiling"],
                    "memory_ok": r["memory_ok"],
                    "capability_ok": r["capability_ok"],
                }
            )
    return pd.DataFrame(rows)


def plot_results(inter: pd.DataFrame, mc: pd.DataFrame, grid: pd.DataFrame) -> dict:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    # Heatmap habitat x workload viability
    pivot = inter.pivot(index="workload", columns="habitat", values="viable_replication")
    plt.figure(figsize=(10, 5))
    plt.imshow(pivot.astype(float).values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=30, ha="right")
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.colorbar(label="viable_replication")
    plt.title("API ceiling × capability floor intersection")
    plt.tight_layout()
    plt.savefig(FIG / "api_ceiling_intersection_heatmap.png", dpi=150)
    plt.close()

    # Binding constraints in MC
    vc = mc["binding_constraints"].value_counts(normalize=True).head(12)
    plt.figure(figsize=(9, 4.5))
    vc.iloc[::-1].plot(kind="barh")
    plt.xlabel("Share of Monte Carlo draws")
    plt.title("Which constraints bind when replication fails/succeeds?")
    plt.tight_layout()
    plt.savefig(FIG / "api_ceiling_binding_constraints.png", dpi=150)
    plt.close()

    # Capability vs memory frontier
    g = grid.copy()
    # bin for viz
    g["cap_bin"] = pd.cut(g["capability"], bins=20)
    g["mem_bin"] = pd.cut(g["state_tokens"], bins=20)
    heat = g.groupby(["cap_bin", "mem_bin"], observed=False)["viable"].mean().unstack()
    plt.figure(figsize=(8, 6))
    plt.imshow(heat.values, origin="lower", aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    plt.xlabel("Memory footprint (state tokens, binned)")
    plt.ylabel("Capability (binned)")
    plt.title("Hobby API: viability in capability × memory space")
    plt.colorbar(label="P(viable)")
    plt.tight_layout()
    plt.savefig(FIG / "api_ceiling_capability_memory_frontier.png", dpi=150)
    plt.close()

    summary = {
        "n_habitat_workload_pairs": int(len(inter)),
        "viable_pair_rate": float(inter["viable_replication"].mean()),
        "under_ceiling_rate": float(inter["under_api_ceiling"].mean()),
        "mc_n": int(len(mc)),
        "mc_viable_rate": float(mc["viable_replication"].mean()),
        "mc_viable_ci95": [
            float(mc["viable_replication"].mean() - 1.96 * mc["viable_replication"].std(ddof=1) / np.sqrt(len(mc))),
            float(mc["viable_replication"].mean() + 1.96 * mc["viable_replication"].std(ddof=1) / np.sqrt(len(mc))),
        ],
        "mc_memory_fail_rate": float((~mc["memory_ok"]).mean()),
        "mc_budget_fail_rate": float((~mc["budget_ok"]).mean()),
        "mc_throughput_fail_rate": float((~mc["throughput_ok"]).mean()),
        "mc_capability_fail_rate": float((~mc["capability_ok"]).mean()),
        "top_binding": vc.head(5).to_dict(),
        "interpretation": (
            "API/memory ceilings are the practical analogue of IoT size ceilings for "
            "agents that live on hosted APIs. Viability requires joint satisfaction of "
            "context memory, throughput, budget, and capability floor."
        ),
    }
    (TAB / "api_ceiling_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)

    inter = build_intersection_table()
    inter.to_csv(TAB / "api_ceiling_intersection.csv", index=False)
    inter.to_csv(PROC / "api_ceiling_intersection.csv", index=False)

    mc = monte_carlo_ceiling_uncertainty(n=8000)
    mc.to_csv(TAB / "api_ceiling_monte_carlo.csv", index=False)

    grid = capability_vs_ceiling_frontier()
    grid.to_csv(TAB / "api_ceiling_capability_memory_grid.csv", index=False)

    summary = plot_results(inter, mc, grid)
    print(json.dumps(summary, indent=2))
    print("\nViable pairs:")
    print(inter[inter["viable_replication"]][["habitat", "workload", "spawn_cost_usd"]].to_string(index=False))


if __name__ == "__main__":
    main()
