"""Integrate all workstreams into a single findings JSON + markdown brief."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else {}


def main():
    idx = load_json(PROC / "precondition_index.json")
    legal = load_json(TAB / "legal_summary.json")
    gh = load_json(TAB / "github_agent_scaffold_summary.json")
    priors = (
        pd.read_csv(TAB / "literature_derived_priors.csv")
        if (TAB / "literature_derived_priors.csv").exists()
        else pd.DataFrame()
    )
    r0 = (
        pd.read_csv(TAB / "r0_defense_scenarios.csv")
        if (TAB / "r0_defense_scenarios.csv").exists()
        else pd.DataFrame()
    )
    econ = (
        pd.read_csv(TAB / "economy_persist_sweep.csv")
        if (TAB / "economy_persist_sweep.csv").exists()
        else pd.DataFrame()
    )
    dag = (
        pd.read_csv(TAB / "dag_vs_tree_fitness.csv")
        if (TAB / "dag_vs_tree_fitness.csv").exists()
        else pd.DataFrame()
    )

    key_priors = {}
    if len(priors):
        for _, row in priors[priors["quantity"].str.startswith("Q")].iterrows():
            key_priors[row["quantity"]] = {
                "p5": row["p5"],
                "p50": row["p50"],
                "p95": row["p95"],
            }

    findings = {
        "thesis_supported_components": [
            "IoT habitat at Kimwolf-scale (1e6–4e6) makes weight-based endemicity geometrically plausible if R0>1",
            "Small open-weight models show rising compute frontier in ≤35B band (Epoch)",
            "Payment rails exist at scale but TRM implies true agentic commerce may be << headline txs",
            "Models: eradication selects stealth; DAG merges beat trees under rotating defenses; earn-spawn persists when earn>>takedown",
            "Law: intentional worms fit CFAA; negligent/economic/multi-parent agent scenarios systematically gap",
        ],
        "precondition_index": idx,
        "r0_defense_scenarios": r0.to_dict(orient="records") if len(r0) else [],
        "economy_high_persist_cells": (
            econ.sort_values("persist_rate", ascending=False).head(3).to_dict(orient="records")
            if len(econ)
            else []
        ),
        "dag_final_advantage": float(dag["dag_minus_tree"].iloc[-1]) if len(dag) else None,
        "dag_recovery": load_json(TAB / "dag_vs_tree_recovery.json"),
        "legal": legal,
        "github_scaffolds": {
            k: gh.get(k)
            for k in ["n_unique_repos", "median_stars", "feature_rates", "high_feature_repos"]
        },
        "literature_priors_operational": key_priors,
        "robust_claims": [
            {
                "claim": "Habitat for slow weight-based replicators already exists at million-device scale",
                "confidence": "high",
                "basis": "Kimwolf/Aisuru empirical botnet sizes",
            },
            {
                "claim": "Machine payment infrastructure is live but headline volume overstates autonomous agent commerce",
                "confidence": "high",
                "basis": "x402 Fireblocks monthly series + TRM agentic-share bounds",
            },
            {
                "claim": "Under eradication pressure, stealth phenotypes dominate loud ones",
                "confidence": "medium-high",
                "basis": "selection model; standard virulence-detection tradeoff",
            },
            {
                "claim": "Under modular traits + rotating defenses, archive merges improve post-rotation recovery vs tree-only lineages",
                "confidence": "medium-low",
                "basis": "toy simulation (see dag_vs_tree_recovery.json); sensitive to assumptions; needs specialist model",
            },
            {
                "claim": "CFAA/Lacey analogues are inadequate for negligent escape and economic self-sovereign agents",
                "confidence": "high",
                "basis": "coded doctrine matrix inadequacy index",
            },
        ],
        "non_claims": [
            "We did not observe a wild AI weight-based replicator",
            "Literature priors are not expert survey results",
            "No offensive cyber methods were developed",
        ],
    }

    (OUT / "FINDINGS.json").write_text(json.dumps(findings, indent=2))

    md = ["# Cyber Cambrian — Research Findings Brief", ""]
    md.append("## Precondition index")
    md.append("```json")
    md.append(json.dumps(idx, indent=2))
    md.append("```")
    md.append("")
    md.append("## Robust claims")
    for c in findings["robust_claims"]:
        md.append(f"- **{c['claim']}** (confidence: {c['confidence']}) — {c['basis']}")
    md.append("")
    md.append("## Explicit non-claims")
    for c in findings["non_claims"]:
        md.append(f"- {c}")
    md.append("")
    md.append("## Artifacts")
    md.append("- Figures: `research/outputs/figures/`")
    md.append("- Tables: `research/outputs/tables/`")
    md.append("- Elicitation instrument: `research/elicitation/instrument.json`")
    (OUT / "FINDINGS.md").write_text("\n".join(md))
    print((OUT / "FINDINGS.md").read_text())


if __name__ == "__main__":
    main()
