"""FINDINGS v3 after fair-comparison and prior-sensitivity patches."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
OUT = ROOT / "outputs"


def loadj(name: str):
    p = TAB / name
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    fair = loadj("fair_comparison_contrasts.json")
    priors = loadj("api_ceiling_prior_finding.json")
    api = loadj("api_ceiling_summary.json")
    sir = loadj("sir_robust_summary.json")
    coupled = loadj("coupled_key_contrasts.json")

    fair_sum = (
        pd.read_csv(TAB / "fair_comparison_summary.csv")
        if (TAB / "fair_comparison_summary.csv").exists()
        else pd.DataFrame()
    )
    prior_sum = (
        pd.read_csv(TAB / "api_ceiling_prior_summary.csv")
        if (TAB / "api_ceiling_prior_summary.csv").exists()
        else pd.DataFrame()
    )

    md = [
        "# FINDINGS v3 — Patched arguments",
        "",
        "This brief supersedes v2 where they conflict. See `ARGUMENT_WEAKNESSES.md` and `CLAIMS.md`.",
        "",
        "## Thesis (careful form)",
        "",
        "Under explicit simulation assumptions, persistence is jointly gated by an "
        "API/memory/compute ceiling and a capability floor. Market earning and host "
        "compromise can each sustain lineages when strong. Directed (WSP-like) mutation "
        "and eradication intensity move outcomes as expected. Numeric rates are "
        "**mechanism results**, not calibrated forecasts of the public internet.",
        "",
        "## Patch 1 — Matched-parameter path comparison",
        "",
    ]
    if len(fair_sum):
        strict = fair_sum[fair_sum["metric"] == "persist_strict"].sort_values(
            "mean", ascending=False
        )
        for _, r in strict.iterrows():
            md.append(
                f"- **{r['scenario']}**: strict persist {r['mean']:.3f} "
                f"[{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]"
            )
        md.append("")
        md.append("Contrasts:")
        for k, v in fair.items():
            if k != "interpretation":
                md.append(f"- `{k}`: **{v}**")
        md.append("")
        md.append(f"_{fair.get('interpretation','')}_")
        md.append("")

    md.append("## Patch 2 — API ceiling prior sensitivity")
    md.append("")
    if len(prior_sum):
        for _, r in prior_sum.iterrows():
            md.append(
                f"- **{r['prior']}**: viable {r['viable_rate']:.3f} "
                f"(±{r['viable_ci95_half']:.3f}); "
                f"capability_fail={r['capability_fail']:.3f}, "
                f"memory_fail={r['memory_fail']:.3f}"
            )
        md.append("")
        md.append(f"_{priors.get('finding','')}_")
        md.append("")
    else:
        md.append(f"- Baseline MC viable rate still {api.get('mc_viable_rate')}")
        md.append("")

    md.extend(
        [
            "## Stable qualitative results (survive patches)",
            "",
            "- Ceiling off ⇒ compromise channel collapses (fair + SIS).",
            "- Capability below floor ⇒ hybrid strict persistence falls.",
            "- Economics (earn vs compute cost) and eradication remain top OAT drivers.",
            "- Baseline ~33% viable rate is **not** universal; priors move it.",
            "- Prefer `persist_strict` over weak `persisted` when citing coupled sims.",
            "",
            "## Still not claimed",
            "",
            "- Wild Cyber Cambrian already underway",
            "- Hybrid always dominates single paths",
            "- Literature priors = expert survey",
            "- Court outcomes from doctrinal coding",
            "",
        ]
    )
    if sir:
        md.append("## SIS note")
        md.append("")
        md.append(
            f"- Grid endemic fraction ceiling1={sir.get('grid_endemic_rate_ceiling1')}, "
            f"ceiling0={sir.get('grid_endemic_rate_ceiling0')}"
        )
        md.append("")

    (OUT / "FINDINGS_v3.md").write_text("\n".join(md))
    (OUT / "FINDINGS_v3.json").write_text(
        json.dumps(
            {
                "fair": fair,
                "priors": priors,
                "api_baseline": api,
                "sir": sir,
                "coupled_legacy": coupled,
            },
            indent=2,
        )
    )
    print((OUT / "FINDINGS_v3.md").read_text())


if __name__ == "__main__":
    main()
