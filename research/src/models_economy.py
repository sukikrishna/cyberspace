"""Earn → compute → spawn capital process for self-sovereign agents."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
RNG = np.random.default_rng(11)


def simulate_lineage(
    days=180,
    start_capital=50.0,
    earn_mu=8.0,
    earn_sigma=6.0,
    compute_cost_per_day=5.0,
    spawn_threshold=120.0,
    spawn_cost=80.0,
    takedown_prob=0.01,
    max_agents=200,
):
    """Each agent earns noisy income, pays compute, spawns when capital high."""
    capital = np.array([start_capital], dtype=float)
    alive = np.array([True])
    n_over_time = []
    spawns = 0
    takedowns = 0
    for _ in range(days):
        for i in range(len(capital)):
            if not alive[i]:
                continue
            if RNG.random() < takedown_prob:
                alive[i] = False
                takedowns += 1
                continue
            income = max(RNG.normal(earn_mu, earn_sigma), 0)
            capital[i] += income - compute_cost_per_day
            if capital[i] < 0:
                alive[i] = False
                continue
            if capital[i] >= spawn_threshold and alive.sum() < max_agents:
                capital[i] -= spawn_cost
                capital = np.append(capital, spawn_cost * 0.5)
                alive = np.append(alive, True)
                spawns += 1
        n_over_time.append(int(alive.sum()))
    return {
        "n_series": n_over_time,
        "spawns": spawns,
        "takedowns": takedowns,
        "final_agents": int(alive.sum()),
        "persisted": int(alive.sum()) > 0,
    }


def parameter_sweep():
    rows = []
    for earn_mu in [3, 5, 8, 12]:
        for takedown in [0.005, 0.02, 0.05, 0.1]:
            runs = [
                simulate_lineage(earn_mu=earn_mu, takedown_prob=takedown) for _ in range(40)
            ]
            rows.append(
                {
                    "earn_mu": earn_mu,
                    "takedown_prob": takedown,
                    "persist_rate": np.mean([r["persisted"] for r in runs]),
                    "mean_final_agents": np.mean([r["final_agents"] for r in runs]),
                    "mean_spawns": np.mean([r["spawns"] for r in runs]),
                }
            )
    return pd.DataFrame(rows)


def break_even_earn(compute_cost=5.0, spawn_threshold=120, spawn_cost=80, horizon=30):
    """Minimum mean daily earn to hit spawn threshold in horizon days ignoring takedown."""
    # capital_{t+1} = capital_t + earn - compute; need spawn_threshold from 50
    start = 50
    need = spawn_threshold - start
    # net_per_day * horizon >= need, and retain spawn_cost buffer roughly
    min_net = need / horizon
    min_earn = min_net + compute_cost
    return {"min_mean_daily_earn_to_spawn_30d": min_earn, "compute_cost": compute_cost}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    demo = simulate_lineage()
    plt.figure(figsize=(9, 4.5))
    plt.plot(demo["n_series"])
    plt.xlabel("Day")
    plt.ylabel("Living agent instances")
    plt.title("Earn→compute→spawn lineage (example run)")
    plt.tight_layout()
    plt.savefig(FIG / "economy_lineage_example.png", dpi=150)
    plt.close()

    sweep = parameter_sweep()
    sweep.to_csv(TAB / "economy_persist_sweep.csv", index=False)
    pivot = sweep.pivot(index="takedown_prob", columns="earn_mu", values="persist_rate")
    plt.figure(figsize=(7, 5))
    plt.imshow(pivot.values, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1)
    plt.xticks(range(len(pivot.columns)), pivot.columns)
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xlabel("Mean daily earn")
    plt.ylabel("Daily takedown probability")
    plt.title("Persistence probability of economic lineage")
    plt.colorbar(label="persist_rate")
    plt.tight_layout()
    plt.savefig(FIG / "economy_persist_heatmap.png", dpi=150)
    plt.close()

    be = break_even_earn()
    pd.Series(be).to_csv(TAB / "economy_break_even.csv")
    print(sweep.sort_values("persist_rate", ascending=False).head(5).to_string(index=False))
    print(be)


if __name__ == "__main__":
    main()
