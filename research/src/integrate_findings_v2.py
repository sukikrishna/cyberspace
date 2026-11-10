"""Integrate robust suite outputs into FINDINGS_v2."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
OUT = ROOT / "outputs"


def loadj(name):
    p = TAB / name
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    api = loadj("api_ceiling_summary.json")
    sir = loadj("sir_robust_summary.json")
    coupled = loadj("coupled_key_contrasts.json")
    legal = loadj("legal_summary.json")

    scen = (
        pd.read_csv(TAB / "coupled_scenario_stats.csv")
        if (TAB / "coupled_scenario_stats.csv").exists()
        else pd.DataFrame()
    )
    sens = (
        pd.read_csv(TAB / "coupled_sensitivity_oat.csv")
        if (TAB / "coupled_sensitivity_oat.csv").exists()
        else pd.DataFrame()
    )

    top_sens = []
    if len(sens):
        tmp = (
            sens.assign(abs_delta=lambda d: d["persist_delta_vs_baseline"].abs())
            .sort_values("abs_delta", ascending=False)
            .groupby("factor", as_index=False)
            .first()
            .sort_values("abs_delta", ascending=False)
        )
        top_sens = tmp[["factor", "value", "persist_rate", "persist_delta_vs_baseline"]].to_dict(
            orient="records"
        )

    findings = {
        "title": "Cyber Cambrian robust suite v2 — API/memory ceilings + coupled ecology",
        "reframing": (
            "IoT size ceiling is reframed for API-based agents as the joint constraint of "
            "context memory, token/request throughput, and daily USD budget. Replication is "
            "viable only when capability also clears a floor (intersection condition)."
        ),
        "api_ceiling": api,
        "sir_robust": sir,
        "coupled_contrasts": coupled,
        "coupled_scenario_stats": scen.to_dict(orient="records") if len(scen) else [],
        "top_sensitivity_factors": top_sens,
        "legal": legal,
        "strong_results": [
            {
                "result": "Ceiling gate is first-order",
                "evidence": (
                    "hybrid persist 0.84→0.55 above ceiling; SIS endemic rate 1.0 under "
                    "ceiling vs 0.0 above (see CLAIMS.md C4–C6)"
                ),
            },
            {
                "result": "Capability floor binds independently",
                "evidence": (
                    "below-floor hybrid ~0.55; API MC capability fail ~48% "
                    "(prior-dependent; CLAIMS.md C2–C3)"
                ),
            },
            {
                "result": "Either persistence path can suffice if strong",
                "evidence": (
                    "markets-only ~0.97 and compromise-only ~0.99 under ceiling; "
                    "hybrid ~0.84 with moderate params (C7; not 'hybrid always wins')"
                ),
            },
            {
                "result": "WSP-like mutation raises persistence",
                "evidence": "wsp_vs_no_mutation ≈ +0.41 in stylized model (C8)",
            },
            {
                "result": "Eradication selects stealth / cuts persistence",
                "evidence": "strong eradication persist ~0.41; stealth share rises with intensity",
            },
            {
                "result": "Law still misfits non-classic cases",
                "evidence": legal.get("finding"),
            },
        ],
    }
    (OUT / "FINDINGS_v2.json").write_text(json.dumps(findings, indent=2))

    md = ["# FINDINGS v2 — Robust end-to-end suite", ""]
    md.append(findings["reframing"])
    md.append("")
    md.append("## API / memory ceiling")
    md.append(f"- Discrete viable pair rate: **{api.get('viable_pair_rate')}**")
    md.append(
        f"- Monte Carlo viable rate: **{api.get('mc_viable_rate')}** "
        f"(95% CI {api.get('mc_viable_ci95')})"
    )
    md.append(f"- Memory fail rate: {api.get('mc_memory_fail_rate')}")
    md.append(f"- Budget fail rate: {api.get('mc_budget_fail_rate')}")
    md.append(f"- Capability fail rate: {api.get('mc_capability_fail_rate')}")
    md.append("")
    md.append("## Coupled ecology contrasts")
    for k, v in coupled.items():
        if k != "finding":
            md.append(f"- `{k}`: **{v}**")
    md.append("")
    md.append(f"_{coupled.get('finding','')}_")
    md.append("")
    md.append("## Scenario persistence (mean, 95% bootstrap CI)")
    if len(scen):
        for _, r in scen.sort_values("persist_mean", ascending=False).iterrows():
            md.append(
                f"- **{r['scenario']}**: {r['persist_mean']:.3f} "
                f"[{r['persist_ci95_lo']:.3f}, {r['persist_ci95_hi']:.3f}]"
            )
    md.append("")
    md.append("## Top sensitivity factors")
    for r in top_sens[:8]:
        md.append(
            f"- `{r['factor']}={r['value']}` → persist {r['persist_rate']:.3f} "
            f"(Δ {r['persist_delta_vs_baseline']:+.3f})"
        )
    md.append("")
    md.append("## Strong results")
    for s in findings["strong_results"]:
        md.append(f"- **{s['result']}** — {s['evidence']}")
    (OUT / "FINDINGS_v2.md").write_text("\n".join(md))
    print((OUT / "FINDINGS_v2.md").read_text())


if __name__ == "__main__":
    main()
