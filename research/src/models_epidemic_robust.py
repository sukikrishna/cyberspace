"""Large-scale SIR robustness: bootstrap CIs, host heterogeneity, ceiling gate."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
RNG = np.random.default_rng(99)


def simulate_sir_heterogeneous(
    n_hosts=50_000,
    i0=20,
    days=200,
    mean_contacts=5.0,
    infect_p=0.025,
    recovery=0.08,
    under_ceiling=1.0,
    capability_gate=1.0,
    seed=0,
):
    """Heterogeneous mean-field SIR with lognormal contact rates (fast vectorized)."""
    rng = np.random.default_rng(seed)
    # discretize into contact-rate classes for speed while keeping heterogeneity
    n_classes = 40
    class_contacts = rng.lognormal(np.log(mean_contacts), 0.6, size=n_classes)
    weights = np.ones(n_classes) / n_classes
    hosts_per = (weights * n_hosts).astype(int)
    hosts_per[-1] += n_hosts - hosts_per.sum()

    S = hosts_per.astype(float)
    I = np.zeros(n_classes, dtype=float)
    R = np.zeros(n_classes, dtype=float)
    # seed initial infections in highest-contact classes
    remaining = float(i0)
    for c in np.argsort(-class_contacts):
        take = min(remaining, S[c])
        S[c] -= take
        I[c] += take
        remaining -= take
        if remaining <= 0:
            break

    # Stronger capability gate: below ~0.5 effective transmission collapses
    gated = float(capability_gate) ** 2
    p = infect_p * under_ceiling * gated
    # SIS: cleaned hosts return to susceptible (re-infectable IoT / API accounts)
    I_series = []
    for _ in range(days):
        I_series.append(float(I.sum()))
        if I.sum() < 1e-9:
            I_series.extend([0.0] * (days - len(I_series)))
            break
        force = p * np.sum(class_contacts * I) / max(n_hosts, 1)
        new_inf = S * class_contacts * force
        new_inf = np.minimum(new_inf, S)
        new_clear = recovery * I
        S += new_clear - new_inf
        I += new_inf - new_clear
        # keep R unused in SIS; retain for API compatibility
        R *= 0.0
        I = np.clip(I, 0, None)
        S = np.clip(S, 0, None)
    return np.array(I_series)


def mean_field_r0(contacts, infect_p, recovery, under_ceiling=1.0, capability_gate=1.0):
    return contacts * infect_p * under_ceiling * (capability_gate**2) / recovery


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    # R0 grid with ceiling × capability
    rows = []
    for ceiling in [0.0, 0.5, 1.0]:
        for gate in [0.2, 0.5, 1.0]:
            for contacts in [2, 5, 10]:
                for p in [0.01, 0.02, 0.05]:
                    for rec in [0.05, 0.1, 0.2]:
                        r0 = mean_field_r0(contacts, p, rec, ceiling, gate)
                        rows.append(
                            {
                                "under_ceiling": ceiling,
                                "capability_gate": gate,
                                "contacts": contacts,
                                "infect_p": p,
                                "recovery": rec,
                                "R0": r0,
                                "endemic": r0 > 1,
                            }
                        )
    grid = pd.DataFrame(rows)
    grid.to_csv(TAB / "sir_ceiling_r0_grid.csv", index=False)

    # Monte Carlo heterogeneous SIR for key regimes
    regimes = {
        "under_ceiling_capable": dict(under_ceiling=1.0, capability_gate=1.0, infect_p=0.025),
        "under_ceiling_weak_cap": dict(under_ceiling=1.0, capability_gate=0.3, infect_p=0.025),
        "above_ceiling": dict(under_ceiling=0.0, capability_gate=1.0, infect_p=0.025),
        "hardened_recovery": dict(under_ceiling=1.0, capability_gate=1.0, infect_p=0.025, recovery=0.25),
    }
    mc_rows = []
    traj_store = {}
    for name, params in regimes.items():
        peaks = []
        finals = []
        endemic = []
        for s in range(200):
            kw = dict(n_hosts=20_000, i0=15, days=150, mean_contacts=5.0, recovery=0.08, seed=s)
            kw.update(params)
            series = simulate_sir_heterogeneous(**kw)
            peaks.append(series.max())
            finals.append(series[-1])
            endemic.append(series[-1] > 50)
        finals_arr = np.asarray(finals, dtype=float)
        mc_rows.append(
            {
                "regime": name,
                "peak_mean": float(np.mean(peaks)),
                "peak_ci_lo": float(np.percentile(peaks, 2.5)),
                "peak_ci_hi": float(np.percentile(peaks, 97.5)),
                "final_mean": float(np.mean(finals_arr)),
                "final_median": float(np.median(finals_arr)),
                "final_infected_fraction": float(np.mean(finals_arr) / 20_000),
                "endemic_rate": float(np.mean(endemic)),
                "n": 200,
            }
        )
        # save one example trajectory
        traj_store[name] = simulate_sir_heterogeneous(
            **{**dict(n_hosts=20_000, i0=15, days=150, mean_contacts=5.0, recovery=0.08, seed=1), **params}
        ).tolist()
        print(name, mc_rows[-1])

    mc = pd.DataFrame(mc_rows)
    mc.to_csv(TAB / "sir_heterogeneous_mc.csv", index=False)
    (TAB / "sir_example_trajectories.json").write_text(json.dumps(traj_store))

    plt.figure(figsize=(9, 5))
    for name, series in traj_store.items():
        plt.plot(series, label=name)
    plt.xlabel("Day")
    plt.ylabel("Infected hosts")
    plt.title("Heterogeneous-host SIR with API/IoT ceiling gate")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "sir_heterogeneous_regimes.png", dpi=150)
    plt.close()

    # endemic probability vs ceiling from grid
    g = grid.groupby("under_ceiling")["endemic"].mean()
    plt.figure(figsize=(6, 4))
    g.plot(kind="bar", color="#4C78A8")
    plt.ylabel("Fraction of param grid with R0>1")
    plt.xlabel("under_ceiling")
    plt.title("Ceiling gate collapses endemic region")
    plt.tight_layout()
    plt.savefig(FIG / "sir_endemic_vs_ceiling.png", dpi=150)
    plt.close()

    summary = {
        "grid_endemic_rate_ceiling1": float(grid.loc[grid["under_ceiling"] == 1, "endemic"].mean()),
        "grid_endemic_rate_ceiling0": float(grid.loc[grid["under_ceiling"] == 0, "endemic"].mean()),
        "mc": mc.to_dict(orient="records"),
    }
    (TAB / "sir_robust_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2)[:1500])


if __name__ == "__main__":
    main()
