"""Matched-parameter fair comparisons to patch unmatched-scenario weakness.

Compares markets-only / compromise-only / hybrid with identical earn, infect,
eradication, ceiling, and capability settings. Reports weak and strict persistence.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models_coupled_ecology import SimConfig, run_monte_carlo, simulate

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
SRC = Path(__file__).resolve().parent


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["persist_strict"] = out["final_agents"] >= 10
    out["persist_hosts"] = out["final_infected_hosts"] >= 50
    out["persist_either_strict"] = out["persist_strict"] | out["persist_hosts"]
    return out


def matched_suite(n: int = 400) -> pd.DataFrame:
    """Same backbone params; only which channels are enabled differs."""
    backbone = dict(
        days=180,
        hosts=50_000,
        i0=5,
        earn_mu=6.0,
        earn_sigma=4.0,
        compute_cost=4.0,
        spawn_threshold=100.0,
        spawn_cost=60.0,
        start_capital=40.0,
        base_infect_p=0.02,
        contacts_per_day=4.0,
        base_takedown=0.02,
        eradication_start=60,
        eradication_intensity=0.15,
        capability=0.55,
        capability_floor=0.5,
        under_ceiling=1.0,
        mutate_p=0.05,
        wsp_enabled=False,
        max_agents=5_000,
    )
    scenarios = {
        "matched_markets_only": SimConfig(
            **{**backbone, "base_infect_p": 0.0}
        ),
        "matched_compromise_only": SimConfig(
            **{
                **backbone,
                # disable market spawn by impossible threshold; keep living cost low on hosts
                "spawn_threshold": 1e12,
                "earn_mu": 0.0,
                "compute_cost": 0.5,
            }
        ),
        "matched_hybrid": SimConfig(**backbone),
        "matched_hybrid_above_ceiling": SimConfig(**{**backbone, "under_ceiling": 0.0}),
        "matched_hybrid_below_capability": SimConfig(
            **{**backbone, "capability": 0.35, "capability_floor": 0.55}
        ),
        "matched_hybrid_wsp": SimConfig(
            **{**backbone, "wsp_enabled": True, "mutate_p": 0.08}
        ),
        "matched_none_both_off": SimConfig(
            **{**backbone, "base_infect_p": 0.0, "spawn_threshold": 1e12, "earn_mu": 0.0}
        ),
    }
    # Note: compromise_only still differs on compute_cost (host subsidy analogue).
    # Add a pure matched compromise that keeps compute_cost=4 but allows host subsidy path only.
    scenarios["matched_compromise_only_same_cost"] = SimConfig(
        **{
            **backbone,
            "spawn_threshold": 1e12,
            "earn_mu": 0.0,
            # compute_cost stays 4.0; survival relies on infected-host subsidy in simulate()
        }
    )

    frames = []
    for name, cfg in scenarios.items():
        df = enrich(run_monte_carlo(cfg, n=n, seed0=(hash(name) % 50_000) + 17))
        df["scenario"] = name
        frames.append(df)
        print(
            f"{name}: weak={df['persisted'].mean():.3f} "
            f"strict={df['persist_strict'].mean():.3f} "
            f"either_strict={df['persist_either_strict'].mean():.3f}"
        )
    return pd.concat(frames, ignore_index=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario, g in df.groupby("scenario"):
        for metric in ["persisted", "persist_strict", "persist_either_strict"]:
            x = g[metric].astype(float).values
            se = np.sqrt(x.mean() * (1 - x.mean()) / len(x))
            rows.append(
                {
                    "scenario": scenario,
                    "metric": metric,
                    "mean": float(x.mean()),
                    "ci95_lo": float(x.mean() - 1.96 * se),
                    "ci95_hi": float(x.mean() + 1.96 * se),
                    "mean_final_agents": float(g["final_agents"].mean()),
                    "mean_peak_hosts": float(g["peak_hosts"].mean()),
                    "n": int(len(g)),
                }
            )
    return pd.DataFrame(rows)


def plot(summary: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    sub = summary[summary["metric"] == "persist_strict"].sort_values("mean")
    plt.figure(figsize=(10, 5))
    plt.barh(sub["scenario"], sub["mean"], xerr=1.96 * (sub["mean"] * (1 - sub["mean"]) / sub["n"]).pow(0.5))
    plt.xlabel("Strict persistence P(final_agents ≥ 10)")
    plt.title("Matched-parameter fair comparison")
    plt.tight_layout()
    plt.savefig(FIG / "fair_comparison_strict_persist.png", dpi=150)
    plt.close()


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    df = matched_suite(n=400)
    df.to_csv(TAB / "fair_comparison_monte_carlo.csv", index=False)
    summary = summarize(df)
    summary.to_csv(TAB / "fair_comparison_summary.csv", index=False)
    plot(summary)

    strict = summary[summary["metric"] == "persist_strict"].set_index("scenario")["mean"]
    contrasts = {
        "hybrid_minus_markets_strict": float(strict.get("matched_hybrid", np.nan) - strict.get("matched_markets_only", np.nan)),
        "hybrid_minus_compromise_same_cost_strict": float(
            strict.get("matched_hybrid", np.nan) - strict.get("matched_compromise_only_same_cost", np.nan)
        ),
        "hybrid_minus_above_ceiling_strict": float(
            strict.get("matched_hybrid", np.nan) - strict.get("matched_hybrid_above_ceiling", np.nan)
        ),
        "hybrid_minus_below_capability_strict": float(
            strict.get("matched_hybrid", np.nan) - strict.get("matched_hybrid_below_capability", np.nan)
        ),
        "wsp_minus_hybrid_strict": float(
            strict.get("matched_hybrid_wsp", np.nan) - strict.get("matched_hybrid", np.nan)
        ),
        "interpretation": (
            "Matched-parameter suite isolates channel effects. Prefer persist_strict over weak "
            "persisted. Hybrid need not dominate single paths; ceiling/capability gates remain "
            "first-order when parameters are held fixed."
        ),
    }
    (TAB / "fair_comparison_contrasts.json").write_text(json.dumps(contrasts, indent=2))
    print(summary[summary["metric"] == "persist_strict"].to_string(index=False))
    print(json.dumps(contrasts, indent=2))


if __name__ == "__main__":
    main()
