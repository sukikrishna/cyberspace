"""Build processed indicator tables from raw public datasets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "tables"


def process_epoch_open_small() -> pd.DataFrame:
    df = pd.read_csv(RAW / "epoch_notable_ai_models.csv")
    # Normalize accessibility
    access_cols = [c for c in df.columns if "access" in c.lower() or "open" in c.lower()]
    open_col = "Open model weights?" if "Open model weights?" in df.columns else None
    access = df.get("Model accessibility", pd.Series([""] * len(df))).astype(str)
    open_flag = access.str.contains("Open", case=False, na=False)
    if open_col:
        open_flag = open_flag | df[open_col].astype(str).str.contains(
            "yes|true|open", case=False, na=False
        )

    params = pd.to_numeric(df.get("Parameters"), errors="coerce")
    # Epoch sometimes stores absolute counts; sometimes already in scientific notation
    params_b = params / 1e9
    # If already small numbers (<1000), treat as billions already mis-scaled? Epoch uses absolute.
    # Filter language-ish models with known params
    pub = pd.to_datetime(df.get("Publication date"), errors="coerce")
    out = pd.DataFrame(
        {
            "model": df.get("Model"),
            "organization": df.get("Organization"),
            "publication_date": pub,
            "parameters": params,
            "parameters_b": params_b,
            "training_flop": pd.to_numeric(df.get("Training compute (FLOP)"), errors="coerce"),
            "model_accessibility": access,
            "open_weights": open_flag,
            "domain": df.get("Domain"),
        }
    )
    out = out.dropna(subset=["publication_date"])
    out = out[out["publication_date"] >= "2018-01-01"]
    # Small open models: <=35B params (IoT-relevant band with slack)
    small_open = out[(out["open_weights"]) & (out["parameters_b"] > 0) & (out["parameters_b"] <= 35)].copy()
    small_open = small_open.sort_values("publication_date")

    # Quarterly frontier within small-open band by training compute
    small_open["quarter"] = small_open["publication_date"].dt.to_period("Q").astype(str)
    frontier = (
        small_open.dropna(subset=["training_flop"])
        .sort_values(["publication_date", "training_flop"])
        .groupby("quarter", as_index=False)
        .agg(
            n_models=("model", "count"),
            max_flop=("training_flop", "max"),
            median_flop=("training_flop", "median"),
            max_params_b=("parameters_b", "max"),
            median_params_b=("parameters_b", "median"),
        )
    )
    # log10 flop trend
    frontier["log10_max_flop"] = np.log10(frontier["max_flop"].clip(lower=1))
    small_open.to_csv(PROC / "epoch_small_open_models.csv", index=False)
    frontier.to_csv(PROC / "epoch_small_open_quarterly_frontier.csv", index=False)
    return frontier


def process_payments() -> pd.DataFrame:
    pay = pd.read_csv(RAW / "x402_agent_payments.csv", parse_dates=["month"])
    summary = pd.read_csv(RAW / "x402_summary_stats.csv")
    pay["log10_txs"] = np.log10((pay["transactions_millions"] * 1e6).clip(lower=1))
    pay["value_per_tx"] = (pay["value_usd_millions"] * 1e6) / (
        pay["transactions_millions"] * 1e6
    ).clip(lower=1e-9)
    # Speculation vs floor flag
    pay["regime"] = np.where(
        pay["transactions_millions"] > 20, "speculation_spike", "baseline_or_early"
    )
    pay.to_csv(PROC / "x402_monthly_processed.csv", index=False)
    summary.to_csv(PROC / "x402_summary_processed.csv", index=False)
    return pay


def process_habitat() -> pd.DataFrame:
    iot = pd.read_csv(RAW / "iot_botnet_habitat.csv", parse_dates=["date"])
    # Build device-estimate series
    device = iot[iot["metric"].str.contains("infected_devices|infected_hosts")].copy()
    device.to_csv(PROC / "iot_device_estimates.csv", index=False)
    return device


def process_ara_gap() -> pd.DataFrame:
    """Capability floor vs size ceiling narrative as structured series."""
    # Anthropic: ~13.7 ECI/year for best-in-class <=30B; GLM-5.2 as floor.
    # We don't have raw ECI; construct an index from log training flop of small open models
    # plus explicit ARA anchors.
    frontier = pd.read_csv(PROC / "epoch_small_open_quarterly_frontier.csv")
    anchors = pd.read_csv(RAW / "ara_capability_anchors.csv", parse_dates=["date"])
    # Normalize frontier max_flop to 0-1 within sample as proxy capability index
    if len(frontier):
        fmin, fmax = frontier["log10_max_flop"].min(), frontier["log10_max_flop"].max()
        frontier["capability_proxy_0_1"] = (frontier["log10_max_flop"] - fmin) / max(
            fmax - fmin, 1e-9
        )
        # Size ceiling proxy: fraction of small-open models <=26B (Anthropic IoT demo class)
        # Recompute from model table
        models = pd.read_csv(PROC / "epoch_small_open_models.csv", parse_dates=["publication_date"])
        models["quarter"] = models["publication_date"].dt.to_period("Q").astype(str)
        ceil = models.groupby("quarter").apply(
            lambda g: (g["parameters_b"] <= 26).mean(), include_groups=False
        )
        frontier["share_le_26b"] = frontier["quarter"].map(ceil).ffill()
    frontier.to_csv(PROC / "ara_floor_ceiling_proxy.csv", index=False)
    anchors.to_csv(PROC / "ara_anchors_processed.csv", index=False)
    return frontier


def preconditions_index(pay: pd.DataFrame, habitat: pd.DataFrame, frontier: pd.DataFrame) -> dict:
    """Simple 0-1 composite: habitat, payments infrastructure, capability proxy."""
    # Habitat: normalize latest Kimwolf-scale estimate vs Mirai baseline
    hab_vals = habitat["value"].astype(float)
    habitat_score = float(np.clip(np.log10(hab_vals.max() + 1) / np.log10(4e6), 0, 1))

    # Payments: use post-speculation floor months only (exclude spikes >20M txs)
    floor = pay[pay["transactions_millions"] <= 20].sort_values("month")
    if len(floor) == 0:
        floor = pay.sort_values("month").tail(2)
    recent = floor.tail(3)
    # Infrastructure existence score: nonzero recurring activity + retention proxy
    pay_score = float(
        np.clip(
            0.4 * (recent["transactions_millions"].mean() / 5.0)
            + 0.3 * (recent["value_usd_millions"].mean() / 1.0)
            + 0.3 * 1.0,  # rails exist / documented
            0,
            1,
        )
    )

    # Capability: latest frontier proxy
    if len(frontier) and "capability_proxy_0_1" in frontier:
        cap_score = float(frontier["capability_proxy_0_1"].iloc[-1])
    else:
        cap_score = 0.5

    # TRM caution: true agentic share of screened commerce ~0.6%–7.5%
    trm = pd.read_csv(RAW / "x402_summary_stats.csv")
    agentic_low = float(
        trm.loc[trm["metric"] == "trm_estimated_agentic_share_low", "value"].iloc[0]
    )
    agentic_high = float(
        trm.loc[trm["metric"] == "trm_estimated_agentic_share_high", "value"].iloc[0]
    )
    agentic_mid = 0.5 * (agentic_low + agentic_high)
    # Rails exist (pay_score) but autonomy intensity scaled by TRM midpoint vs optimistic 7.5%
    pay_adj = pay_score * (0.25 + 0.75 * (agentic_mid / 0.075))

    composite = {
        "habitat_score": round(habitat_score, 3),
        "payments_raw_score": round(pay_score, 3),
        "payments_trm_adjusted": round(pay_adj, 3),
        "capability_proxy": round(cap_score, 3),
        "precondition_index_raw": round((habitat_score + pay_score + cap_score) / 3, 3),
        "precondition_index_conservative": round(
            (habitat_score + pay_adj + cap_score) / 3, 3
        ),
        "interpretation": (
            "Preconditions for endemic agent ecology are materially present in habitat "
            "and rising in capability; payment rails exist but TRM filters imply much "
            "headline volume is non-agentic. Conservative index is the preferred summary."
        ),
    }
    (PROC / "precondition_index.json").write_text(json.dumps(composite, indent=2))
    return composite


def main() -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    frontier = process_epoch_open_small()
    pay = process_payments()
    habitat = process_habitat()
    process_ara_gap()
    idx = preconditions_index(pay, habitat, frontier)
    # Save compact indicator board
    board = pd.DataFrame(
        [
            {"indicator": k, "value": v}
            for k, v in idx.items()
            if not isinstance(v, str)
        ]
    )
    board.to_csv(OUT / "precondition_index.csv", index=False)
    print(json.dumps(idx, indent=2))


if __name__ == "__main__":
    main()
