"""Epidemic / invasion models for cyberinvasive agents (defensive analysis)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"


def branching_r0_threshold(
    hosts: int = 2_000_000,
    contacts_per_day: float = 5.0,
    infection_prob: float = 0.02,
    recovery_per_day: float = 0.1,
) -> dict:
    """SIR-style R0 = beta * N / gamma on finite well-mixed host pool approx.

    Here beta_effective = contacts * infection_prob / N for density-dependent,
    so R0 = contacts * infection_prob / recovery.
    """
    r0 = contacts_per_day * infection_prob / recovery_per_day
    return {
        "hosts": hosts,
        "contacts_per_day": contacts_per_day,
        "infection_prob": infection_prob,
        "recovery_per_day": recovery_per_day,
        "R0": r0,
        "endemic_if_R0_gt_1": r0 > 1,
        "final_attack_rate_approx": None
        if r0 <= 1
        else float(1 - np.exp(-r0)),  # rough final size heuristic for large N
    }


def simulate_sir(n=2_000_000, i0=10, beta=0.0000001, gamma=0.05, days=180):
    """Classic SIR; beta is transmission rate per S-I pair / day scaled for large N."""
    S = np.zeros(days)
    I = np.zeros(days)
    R = np.zeros(days)
    S[0], I[0], R[0] = n - i0, i0, 0
    for t in range(days - 1):
        new_inf = beta * S[t] * I[t]
        new_rec = gamma * I[t]
        S[t + 1] = max(S[t] - new_inf, 0)
        I[t + 1] = max(I[t] + new_inf - new_rec, 0)
        R[t + 1] = R[t] + new_rec
    return S, I, R


def r0_heatmap() -> pd.DataFrame:
    contacts = np.linspace(1, 20, 20)
    p_inf = np.linspace(0.005, 0.08, 16)
    recovery = 0.1
    rows = []
    for c in contacts:
        for p in p_inf:
            r0 = c * p / recovery
            rows.append(
                {
                    "contacts_per_day": c,
                    "infection_prob": p,
                    "R0": r0,
                    "endemic": r0 > 1,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "r0_parameter_grid.csv", index=False)
    return df


def plot_sir_scenarios():
    FIG.mkdir(parents=True, exist_ok=True)
    # Calibrate beta so R0 = beta*N/gamma
    n = 2_000_000
    gamma = 1 / 14  # ~2 week infectious/infectious-detectable period
    scenarios = {
        "R0=0.7 (contained)": 0.7,
        "R0=1.2 (slow endemic)": 1.2,
        "R0=2.5 (fast invasion)": 2.5,
    }
    plt.figure(figsize=(9, 5))
    for label, r0 in scenarios.items():
        beta = r0 * gamma / n
        S, I, R = simulate_sir(n=n, i0=50, beta=beta, gamma=gamma, days=200)
        plt.plot(I / n, label=label)
    plt.xlabel("Day")
    plt.ylabel("Infected fraction of host pool")
    plt.title("Weight-based replicator invasion on 2M-device IoT-like pool")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "sir_invasion_scenarios.png", dpi=150)
    plt.close()


def takedown_vs_spawn():
    """Lineage persistence if lambda_spawn > lambda_takedown."""
    spawn = np.linspace(0.01, 0.5, 50)
    takedown = np.linspace(0.01, 0.5, 50)
    grid = np.zeros((len(takedown), len(spawn)))
    for i, td in enumerate(takedown):
        for j, sp in enumerate(spawn):
            grid[i, j] = sp / td
    plt.figure(figsize=(7, 5))
    im = plt.imshow(
        grid,
        origin="lower",
        extent=[spawn.min(), spawn.max(), takedown.min(), takedown.max()],
        aspect="auto",
        cmap="coolwarm",
    )
    plt.colorbar(im, label="spawn / takedown ratio")
    xs = np.linspace(0.01, 0.5, 100)
    plt.plot(xs, xs, "k--", label="persistence boundary")
    plt.xlabel("spawn rate λ_spawn (per day)")
    plt.ylabel("takedown rate λ_takedown (per day)")
    plt.title("Lineage persistence condition")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "spawn_vs_takedown.png", dpi=150)
    plt.close()
    return {"boundary": "persist iff spawn > takedown"}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    base = branching_r0_threshold()
    # Habitat-informed scenarios using Kimwolf-scale hosts
    scenarios = []
    for name, c, p, g in [
        ("weak_iot_defaults", 8.0, 0.03, 0.07),
        ("hardened_defaults", 3.0, 0.01, 0.15),
        ("isp_quarantine_uplift", 5.0, 0.02, 0.25),
    ]:
        d = branching_r0_threshold(contacts_per_day=c, infection_prob=p, recovery_per_day=g)
        d["scenario"] = name
        scenarios.append(d)
    pd.DataFrame(scenarios).to_csv(TAB / "r0_defense_scenarios.csv", index=False)
    (TAB / "r0_base_example.json").write_text(json.dumps(base, indent=2))
    r0_heatmap()
    plot_sir_scenarios()
    takedown_vs_spawn()
    print(pd.DataFrame(scenarios).to_string(index=False))


if __name__ == "__main__":
    main()
