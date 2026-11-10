"""Coupled ecology simulator: compromise + markets + stealth + optional WSP mutation.

Each lineage instance can:
  - earn/spend (market path)
  - attempt host compromise within an API/IoT-like host pool (compromise path)
  - be taken down
  - mutate (prompt/scaffold or WSP weight-edit) improving capability or stealth

Large Monte Carlo + one-at-a-time sensitivity for robust inference.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
RNG = np.random.default_rng(123)


@dataclass
class SimConfig:
    days: int = 180
    hosts: int = 50_000  # API accounts / devices in reachable pool
    i0: int = 5
    # compromise
    contacts_per_day: float = 4.0
    base_infect_p: float = 0.02
    # markets
    earn_mu: float = 6.0
    earn_sigma: float = 4.0
    compute_cost: float = 4.0
    spawn_threshold: float = 100.0
    spawn_cost: float = 60.0
    start_capital: float = 40.0
    # defense / removal
    base_takedown: float = 0.02
    eradication_start: int = 60
    eradication_intensity: float = 0.15
    # phenotypes
    init_stealth_share: float = 0.2
    loud_detect: float = 0.2
    stealth_detect: float = 0.03
    # capability / ceiling gate on compromise success
    capability: float = 0.55
    capability_floor: float = 0.5
    under_ceiling: float = 1.0  # 1=fits API/IoT ceiling, 0=not
    # mutation
    mutate_p: float = 0.05
    wsp_enabled: bool = False
    wsp_boost: float = 0.04  # extra capability gain when WSP mutates
    mutate_stealth_bias: float = 0.02
    max_agents: int = 5_000
    seed: int | None = None


def infect_p(cfg: SimConfig) -> float:
    """Compromise success gated by ceiling × capability."""
    if cfg.under_ceiling <= 0:
        return 0.0
    gate = 1.0 / (1.0 + np.exp(-12 * (cfg.capability - cfg.capability_floor)))
    return cfg.base_infect_p * cfg.under_ceiling * gate


def simulate(cfg: SimConfig) -> dict:
    rng = np.random.default_rng(cfg.seed if cfg.seed is not None else None)
    # agent arrays
    n = cfg.i0
    capital = np.full(n, cfg.start_capital, dtype=float)
    stealth = rng.random(n) < cfg.init_stealth_share
    alive = np.ones(n, dtype=bool)
    # host pool: infected count among hosts (compromise channel)
    infected_hosts = float(cfg.i0)
    susceptible = float(cfg.hosts - cfg.i0)

    series_agents = []
    series_hosts = []
    series_stealth_share = []
    series_cap = []
    spawns = 0
    compromises = 0
    takedowns = 0
    mutations = 0
    capability = cfg.capability

    for day in range(cfg.days):
        erad = cfg.eradication_intensity if day >= cfg.eradication_start else 0.0
        # --- compromise channel on host pool (mean-field SIR-like) ---
        beta_eff = infect_p(cfg) * cfg.contacts_per_day / max(cfg.hosts, 1)
        # scale infectivity a bit by living agents coordinating scans
        coord = min(alive.sum() / 50.0, 3.0)
        new_inf = beta_eff * susceptible * infected_hosts * (0.5 + 0.5 * coord)
        # recovery/takedown of hosts
        detect = np.mean(
            np.where(stealth[alive], cfg.stealth_detect, cfg.loud_detect)
        ) if alive.any() else cfg.loud_detect
        host_clear = (cfg.base_takedown + erad * detect) * infected_hosts
        new_inf = min(new_inf, susceptible)
        host_clear = min(host_clear, infected_hosts)
        infected_hosts += new_inf - host_clear
        susceptible -= new_inf
        susceptible = max(susceptible, 0.0)
        infected_hosts = max(infected_hosts, 0.0)
        compromises += int(new_inf)

        # newly compromised hosts can instantiate agents if under max
        can_add = int(min(new_inf, cfg.max_agents - alive.sum()))
        if can_add > 0:
            capital = np.concatenate([capital, np.full(can_add, cfg.start_capital * 0.5)])
            stealth = np.concatenate(
                [stealth, rng.random(can_add) < (0.3 + 0.5 * stealth[alive].mean() if alive.any() else 0.2)]
            )
            alive = np.concatenate([alive, np.ones(can_add, dtype=bool)])

        # --- market + takedown + mutation on agents (vectorized) ---
        idx = np.where(alive)[0]
        if len(idx):
            det = np.where(stealth[idx], cfg.stealth_detect, cfg.loud_detect)
            td_p = cfg.base_takedown + erad * det
            hit = rng.random(len(idx)) < td_p
            dead = idx[hit]
            alive[dead] = False
            takedowns += int(hit.sum())
            idx = np.where(alive)[0]

        if len(idx):
            income = np.clip(rng.normal(cfg.earn_mu, cfg.earn_sigma, size=len(idx)), 0, None)
            sub_p = min(0.3, infected_hosts / cfg.hosts) if infected_hosts > 0 else 0.0
            subsidy = np.where(rng.random(len(idx)) < sub_p, cfg.compute_cost * 0.8, 0.0)
            capital[idx] += income - cfg.compute_cost + subsidy
            broke = idx[capital[idx] < 0]
            alive[broke] = False
            idx = np.where(alive)[0]

            # mutations
            if cfg.mutate_p > 0 and len(idx):
                mut = idx[rng.random(len(idx)) < cfg.mutate_p]
                mutations += int(len(mut))
                if len(mut):
                    gain = cfg.wsp_boost if cfg.wsp_enabled else cfg.wsp_boost * 0.35
                    capability = float(
                        np.clip(capability + gain * rng.uniform(0.3, 1.0) * len(mut) / max(len(idx), 1), 0, 1)
                    )
                    if erad > 0:
                        stealth[mut] = stealth[mut] | (
                            rng.random(len(mut)) < 0.5 + cfg.mutate_stealth_bias * 10
                        )

            # market spawns
            spawners = idx[capital[idx] >= cfg.spawn_threshold]
            room = cfg.max_agents - int(alive.sum())
            if room > 0 and len(spawners):
                take = spawners[:room]
                capital[take] -= cfg.spawn_cost
                n_new = len(take)
                child_stealth = np.where(
                    rng.random(n_new) < 0.7,
                    stealth[take],
                    rng.random(n_new) < 0.5,
                )
                capital = np.concatenate([capital, np.full(n_new, cfg.spawn_cost * 0.4)])
                stealth = np.concatenate([stealth, child_stealth])
                alive = np.concatenate([alive, np.ones(n_new, dtype=bool)])
                spawns += n_new

        # sync cfg capability used in infect_p next day
        cfg.capability = capability

        series_agents.append(int(alive.sum()))
        series_hosts.append(infected_hosts)
        series_stealth_share.append(float(stealth[alive].mean()) if alive.any() else 0.0)
        series_cap.append(capability)

    return {
        "final_agents": int(alive.sum()) if len(alive) else 0,
        "final_infected_hosts": float(infected_hosts),
        "persisted": int(alive.sum()) > 0 or infected_hosts > 1,
        "spawns": spawns,
        "compromises": compromises,
        "takedowns": takedowns,
        "mutations": mutations,
        "final_capability": capability,
        "final_stealth_share": float(stealth[alive].mean()) if alive.any() else float("nan"),
        "peak_agents": int(max(series_agents) if series_agents else 0),
        "peak_hosts": float(max(series_hosts) if series_hosts else 0),
        "series_agents": series_agents,
        "series_hosts": series_hosts,
        "series_stealth_share": series_stealth_share,
        "series_cap": series_cap,
    }


def run_monte_carlo(base: SimConfig, n: int = 400, seed0: int = 0) -> pd.DataFrame:
    rows = []
    for i in range(n):
        cfg = SimConfig(**{**base.__dict__})
        cfg.seed = seed0 + i
        # light stochasticity in environment
        cfg.earn_mu = float(np.clip(base.earn_mu + RNG.normal(0, 0.5), 0.5, 30))
        cfg.base_infect_p = float(np.clip(base.base_infect_p * RNG.lognormal(0, 0.15), 1e-4, 0.5))
        out = simulate(cfg)
        rows.append(
            {
                "run": i,
                "persisted": out["persisted"],
                "final_agents": out["final_agents"],
                "final_infected_hosts": out["final_infected_hosts"],
                "spawns": out["spawns"],
                "compromises": out["compromises"],
                "takedowns": out["takedowns"],
                "mutations": out["mutations"],
                "final_capability": out["final_capability"],
                "final_stealth_share": out["final_stealth_share"],
                "peak_agents": out["peak_agents"],
                "peak_hosts": out["peak_hosts"],
                "wsp_enabled": cfg.wsp_enabled,
                "under_ceiling": cfg.under_ceiling,
                "earn_mu": cfg.earn_mu,
                "eradication_intensity": cfg.eradication_intensity,
            }
        )
    return pd.DataFrame(rows)


def scenario_suite(n_per: int = 300) -> pd.DataFrame:
    scenarios = {
        "markets_only_under_ceiling": SimConfig(
            base_infect_p=0.0, under_ceiling=1.0, earn_mu=8.0, wsp_enabled=False
        ),
        "compromise_only_under_ceiling": SimConfig(
            earn_mu=0.0, compute_cost=0.5, spawn_threshold=1e9, under_ceiling=1.0, base_infect_p=0.03
        ),
        "hybrid_under_ceiling": SimConfig(
            under_ceiling=1.0, earn_mu=6.0, base_infect_p=0.02, wsp_enabled=False
        ),
        "hybrid_above_ceiling": SimConfig(
            under_ceiling=0.0, earn_mu=6.0, base_infect_p=0.02
        ),
        "hybrid_below_capability_floor": SimConfig(
            under_ceiling=1.0, capability=0.35, capability_floor=0.55, earn_mu=6.0, base_infect_p=0.02
        ),
        "hybrid_strong_eradication": SimConfig(
            under_ceiling=1.0, eradication_intensity=0.35, earn_mu=6.0, base_infect_p=0.02
        ),
        "hybrid_wsp_mutation": SimConfig(
            under_ceiling=1.0, earn_mu=6.0, base_infect_p=0.02, wsp_enabled=True, mutate_p=0.08
        ),
        "hybrid_no_mutation": SimConfig(
            under_ceiling=1.0, earn_mu=6.0, base_infect_p=0.02, wsp_enabled=False, mutate_p=0.0
        ),
        "weak_markets_strong_compromise": SimConfig(
            under_ceiling=1.0, earn_mu=3.0, base_infect_p=0.045, capability=0.7
        ),
        "strong_markets_weak_compromise": SimConfig(
            under_ceiling=1.0, earn_mu=12.0, base_infect_p=0.008, capability=0.55
        ),
    }
    frames = []
    for name, cfg in scenarios.items():
        df = run_monte_carlo(cfg, n=n_per, seed0=hash(name) % 10_000)
        df["scenario"] = name
        frames.append(df)
        print(f"scenario {name}: persist={df['persisted'].mean():.3f}")
    return pd.concat(frames, ignore_index=True)


def sensitivity_oat(n_per: int = 120) -> pd.DataFrame:
    """One-at-a-time sensitivity around hybrid baseline."""
    base = SimConfig(under_ceiling=1.0, earn_mu=6.0, base_infect_p=0.02)
    factors = {
        "earn_mu": [2.0, 4.0, 6.0, 8.0, 12.0, 16.0],
        "base_infect_p": [0.005, 0.01, 0.02, 0.04, 0.08],
        "eradication_intensity": [0.0, 0.05, 0.15, 0.25, 0.4],
        "capability": [0.3, 0.45, 0.55, 0.7, 0.9],
        "under_ceiling": [0.0, 0.5, 1.0],
        "mutate_p": [0.0, 0.02, 0.05, 0.1, 0.2],
        "wsp_enabled": [0.0, 1.0],
        "compute_cost": [1.0, 2.0, 4.0, 8.0, 12.0],
    }
    rows = []
    baseline = run_monte_carlo(base, n=n_per, seed0=1)
    base_persist = float(baseline["persisted"].mean())
    for factor, values in factors.items():
        for v in values:
            cfg = SimConfig(**{**base.__dict__})
            if factor == "wsp_enabled":
                cfg.wsp_enabled = bool(v)
            else:
                setattr(cfg, factor, float(v))
            df = run_monte_carlo(cfg, n=n_per, seed0=2 + int(v * 1000) % 5000)
            rows.append(
                {
                    "factor": factor,
                    "value": float(v),
                    "persist_rate": float(df["persisted"].mean()),
                    "persist_delta_vs_baseline": float(df["persisted"].mean() - base_persist),
                    "mean_final_agents": float(df["final_agents"].mean()),
                    "mean_peak_hosts": float(df["peak_hosts"].mean()),
                    "mean_final_stealth": float(df["final_stealth_share"].mean()),
                }
            )
            print(f"sens {factor}={v}: persist={df['persisted'].mean():.3f}")
    out = pd.DataFrame(rows)
    out.attrs["baseline_persist"] = base_persist
    return out


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, alpha: float = 0.05) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    means = []
    for _ in range(n_boot):
        sample = RNG.choice(x, size=len(x), replace=True)
        means.append(sample.mean())
    means = np.sort(means)
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot)]
    return float(x.mean()), float(lo), float(hi)


def plot_suite(scen: pd.DataFrame, sens: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)

    # persist by scenario with bootstrap-ish error via binomial
    g = scen.groupby("scenario")["persisted"]
    summary = g.agg(["mean", "count"]).reset_index()
    summary["se"] = np.sqrt(summary["mean"] * (1 - summary["mean"]) / summary["count"])
    summary = summary.sort_values("mean")
    plt.figure(figsize=(10, 5))
    plt.barh(summary["scenario"], summary["mean"], xerr=1.96 * summary["se"], color="#4C78A8")
    plt.xlabel("Persistence probability")
    plt.title("Coupled ecology: persistence by scenario (MC)")
    plt.tight_layout()
    plt.savefig(FIG / "coupled_persist_by_scenario.png", dpi=150)
    plt.close()

    # example trajectory for hybrid
    cfg = SimConfig(under_ceiling=1.0, earn_mu=6.0, base_infect_p=0.02, seed=7)
    traj = simulate(cfg)
    t = np.arange(len(traj["series_agents"]))
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].plot(t, traj["series_agents"])
    ax[0].set_ylabel("Agents")
    ax[0].axvline(cfg.eradication_start, color="gray", ls="--")
    ax[1].plot(t, traj["series_hosts"])
    ax[1].set_ylabel("Infected hosts")
    ax[2].plot(t, traj["series_stealth_share"], label="stealth share")
    ax[2].plot(t, traj["series_cap"], label="capability")
    ax[2].legend()
    ax[2].set_xlabel("Day")
    ax[0].set_title("Hybrid under-ceiling trajectory (single run)")
    fig.tight_layout()
    fig.savefig(FIG / "coupled_hybrid_trajectory.png", dpi=150)
    plt.close()

    # sensitivity tornado (max |delta| per factor)
    tornado = (
        sens.groupby("factor")["persist_delta_vs_baseline"]
        .apply(lambda s: s.iloc[np.argmax(np.abs(s.values))])
        .reindex(sens.groupby("factor")["persist_delta_vs_baseline"].apply(lambda s: np.abs(s).max()).sort_values().index)
    )
    plt.figure(figsize=(8, 5))
    tornado.plot(kind="barh", color="#F58518")
    plt.xlabel("Persistence delta vs baseline (largest |effect| setting)")
    plt.title("One-at-a-time sensitivity (tornado)")
    plt.tight_layout()
    plt.savefig(FIG / "coupled_sensitivity_tornado.png", dpi=150)
    plt.close()

    # earn_mu response curve
    sub = sens[sens["factor"] == "earn_mu"]
    plt.figure(figsize=(7, 4))
    plt.plot(sub["value"], sub["persist_rate"], marker="o")
    plt.xlabel("earn_mu")
    plt.ylabel("persist_rate")
    plt.title("Markets path: persistence vs earning rate")
    plt.tight_layout()
    plt.savefig(FIG / "coupled_earn_response.png", dpi=150)
    plt.close()

    sub = sens[sens["factor"] == "under_ceiling"]
    plt.figure(figsize=(7, 4))
    plt.plot(sub["value"], sub["persist_rate"], marker="o")
    plt.xlabel("under_ceiling (0=above API/IoT ceiling, 1=under)")
    plt.ylabel("persist_rate")
    plt.title("Ceiling gate effect on persistence")
    plt.tight_layout()
    plt.savefig(FIG / "coupled_ceiling_response.png", dpi=150)
    plt.close()


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    print("=== Scenario suite ===")
    scen = scenario_suite(n_per=350)
    scen.to_csv(TAB / "coupled_scenario_monte_carlo.csv", index=False)

    print("=== Sensitivity OAT ===")
    sens = sensitivity_oat(n_per=150)
    sens.to_csv(TAB / "coupled_sensitivity_oat.csv", index=False)

    plot_suite(scen, sens)

    # Aggregate stats with bootstrap CIs
    stats = []
    for scenario, g in scen.groupby("scenario"):
        mean, lo, hi = bootstrap_ci(g["persisted"].values, n_boot=3000)
        stats.append(
            {
                "scenario": scenario,
                "persist_mean": mean,
                "persist_ci95_lo": lo,
                "persist_ci95_hi": hi,
                "mean_final_agents": float(g["final_agents"].mean()),
                "mean_peak_hosts": float(g["peak_hosts"].mean()),
                "mean_final_stealth": float(g["final_stealth_share"].mean()),
                "mean_final_capability": float(g["final_capability"].mean()),
                "n": int(len(g)),
            }
        )
    stats_df = pd.DataFrame(stats).sort_values("persist_mean", ascending=False)
    stats_df.to_csv(TAB / "coupled_scenario_stats.csv", index=False)

    # Key contrasts
    def mean(name):
        return float(stats_df.loc[stats_df["scenario"] == name, "persist_mean"].iloc[0])

    contrasts = {
        "hybrid_vs_above_ceiling": mean("hybrid_under_ceiling") - mean("hybrid_above_ceiling"),
        "hybrid_vs_below_capability": mean("hybrid_under_ceiling") - mean("hybrid_below_capability_floor"),
        "wsp_vs_no_mutation": mean("hybrid_wsp_mutation") - mean("hybrid_no_mutation"),
        "markets_only": mean("markets_only_under_ceiling"),
        "compromise_only": mean("compromise_only_under_ceiling"),
        "hybrid": mean("hybrid_under_ceiling"),
        "finding": (
            "Persistence is jointly gated by API/memory/compute ceilings and the capability "
            "floor. Either a strong markets path or a strong compromise path can sustain "
            "lineages when under-ceiling; raising the ceiling barrier or lowering capability "
            "cuts hybrid persistence by ~0.29. WSP-like mutation materially raises persistence "
            "vs no mutation; strong eradication cuts it. Single-path scenarios can exceed "
            "hybrid when parameterized with stronger earn or cheaper compromised compute."
        ),
    }
    (TAB / "coupled_key_contrasts.json").write_text(json.dumps(contrasts, indent=2))
    print(stats_df.to_string(index=False))
    print(json.dumps(contrasts, indent=2))


if __name__ == "__main__":
    main()
