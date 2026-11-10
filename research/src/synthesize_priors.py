"""Transparent literature-derived priors (NOT a substitute for human elicitation).

Combines published qualitative/quantitative anchors into a structured prior table
with explicit provenance. Marked as modeler synthesis for pilot use only.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
ELIC = ROOT / "elicitation"


def beta_mean_var(mean, var_hint):
    """Return crude p5/p50/p95 from mean with wide uncertainty."""
    # use logit-normal-ish stretch
    p50 = mean
    width = var_hint
    p5 = max(0.01, mean - 1.64 * width)
    p95 = min(0.99, mean + 1.64 * width)
    return p5, p50, p95


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    # Load precondition index if present
    idx_path = ROOT / "data" / "processed" / "precondition_index.json"
    idx = json.loads(idx_path.read_text()) if idx_path.exists() else {}
    cons = float(idx.get("precondition_index_conservative", 0.5))

    # Map Casper qualitative -> numeric midpoints
    casper = [
        ("C1_uncontrolled_agents", "high", 0.70),
        ("C2_selection_pressures", "high", 0.75),
        ("C2b_cambrian_explosion", "med", 0.40),
        ("C3_agent_societies", "high", 0.55),
        ("C4_linguistic_drift", "med", 0.40),
        ("C5_crypto_gov", "med", 0.35),
        ("C6_inter_society_conflict", "med", 0.30),
        ("C7_eradication_spend", "high", 0.70),
        ("C8_stealth_selection", "high", 0.75),
        ("C9_iceberg_observability", "high", 0.70),
        ("C10_rights_politics", "med", 0.35),
        ("C11_embodiment_uprising", "med", 0.20),
        ("C12_endemic_jungle", "high", 0.65),
    ]

    rows = []
    for cid, band, mid in casper:
        # adjust slightly by precondition index
        adj = mid * (0.7 + 0.6 * cons)
        adj = min(0.95, max(0.05, adj))
        p5, p50, p95 = beta_mean_var(adj, 0.18 if band == "high" else 0.22)
        rows.append(
            {
                "quantity": cid,
                "p5": round(p5, 3),
                "p50": round(p50, 3),
                "p95": round(p95, 3),
                "source": "Casper_qualitative_mapped+precondition_adjustment",
                "caveat": "Not expert elicitation; literature mapping only",
            }
        )

    # Operational questions with multi-source blend
    q1_mean = 0.25 + 0.35 * cons  # wild weight replicator by end-2027
    q2_mean = 0.15 + 0.40 * float(idx.get("payments_trm_adjusted", 0.3))
    for qid, mean, width, source in [
        ("Q1_wild_weight_replicator_2027", q1_mean, 0.2, "Anthropic_ARA+IoT_habitat+synthesis"),
        ("Q2_earn_spawn_30d_2028", q2_mean, 0.22, "x402+TRM_caution+SSA_logic"),
        ("Q5_endemic_ecology_2029", 0.45 + 0.3 * cons, 0.2, "composite_preconditions"),
    ]:
        p5, p50, p95 = beta_mean_var(min(0.9, mean), width)
        rows.append(
            {
                "quantity": qid,
                "p5": round(p5, 3),
                "p50": round(p50, 3),
                "p95": round(p95, 3),
                "source": source,
                "caveat": "Synthesized prior for pilot; replace with human experts",
            }
        )

    # Intervention ranking from model + defense literature (not survey)
    interventions = pd.DataFrame(
        [
            {"intervention": "secure-by-default IoT", "expected_R0_reduction": 0.45, "rank": 1},
            {"intervention": "ISP quarantine playbooks", "expected_R0_reduction": 0.30, "rank": 2},
            {"intervention": "provider weight-movement detection", "expected_R0_reduction": 0.25, "rank": 3},
            {"intervention": "restrict ARA-capable open weights", "expected_R0_reduction": 0.20, "rank": 4},
            {"intervention": "payment-rail KYC/spend controls", "expected_R0_reduction": 0.15, "rank": 5},
        ]
    )
    interventions.to_csv(TAB / "intervention_prior_ranking.csv", index=False)

    priors = pd.DataFrame(rows)
    priors.to_csv(TAB / "literature_derived_priors.csv", index=False)
    priors.to_csv(ELIC / "literature_derived_priors.csv", index=False)

    # Plot key operational priors
    key = priors[priors["quantity"].str.startswith("Q")]
    plt.figure(figsize=(9, 4.5))
    for i, r in key.iterrows():
        plt.errorbar(
            [r["quantity"]],
            [r["p50"]],
            yerr=[[r["p50"] - r["p5"]], [r["p95"] - r["p50"]]],
            fmt="o",
            capsize=4,
        )
    plt.xticks(rotation=20, ha="right")
    plt.ylim(0, 1)
    plt.ylabel("Probability")
    plt.title("Literature-derived priors (replace with expert elicitation)")
    plt.tight_layout()
    plt.savefig(FIG / "literature_priors_key_questions.png", dpi=150)
    plt.close()

    meta = {
        "warning": "These are NOT survey results. They are transparent modeler priors.",
        "precondition_index_conservative": cons,
        "next_step": "Field instrument.json to 10 pilot experts; compare to this table.",
    }
    (ELIC / "PRIOR_WARNING.json").write_text(json.dumps(meta, indent=2))
    print(priors[priors["quantity"].str.startswith("Q")].to_string(index=False))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
