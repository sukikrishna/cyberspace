"""Figures for observational indicators."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
FIG = ROOT / "outputs" / "figures"


def main():
    FIG.mkdir(parents=True, exist_ok=True)

    frontier = pd.read_csv(PROC / "epoch_small_open_quarterly_frontier.csv")
    if len(frontier):
        plt.figure(figsize=(9, 4.5))
        plt.plot(frontier["quarter"], frontier["log10_max_flop"], marker="o")
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("log10 max training FLOP (small open ≤35B)")
        plt.title("Small open-weight frontier compute proxy over time")
        plt.tight_layout()
        plt.savefig(FIG / "epoch_small_open_flop_frontier.png", dpi=150)
        plt.close()

        plt.figure(figsize=(9, 4.5))
        plt.bar(frontier["quarter"], frontier["n_models"])
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("Count of ≤35B open-weight notable models")
        plt.title("Release intensity in IoT-relevant size band")
        plt.tight_layout()
        plt.savefig(FIG / "epoch_small_open_release_counts.png", dpi=150)
        plt.close()

    pay = pd.read_csv(PROC / "x402_monthly_processed.csv", parse_dates=["month"])
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.plot(pay["month"], pay["transactions_millions"], color="#4C78A8", marker="o", label="txs (M)")
    ax1.set_ylabel("Transactions (millions)")
    ax2 = ax1.twinx()
    ax2.plot(pay["month"], pay["value_usd_millions"], color="#F58518", marker="s", label="value ($M)")
    ax2.set_ylabel("Settled value ($ millions)")
    ax1.set_title("x402 activity: speculation spike vs production floor")
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "x402_txs_and_value.png", dpi=150)
    plt.close()

    iot = pd.read_csv(PROC / "iot_device_estimates.csv", parse_dates=["date"])
    plt.figure(figsize=(9, 4.5))
    for botnet, g in iot.groupby("botnet"):
        plt.scatter(g["date"], g["value"], label=botnet, s=60)
    plt.yscale("log")
    plt.ylabel("Infected devices / hosts (log)")
    plt.title("IoT/Android habitat scale (botnet reference class)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "iot_habitat_scale.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
