"""Aggregate doctrinal gap matrix into quantitative inadequacy scores."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
LEGAL = ROOT / "legal"

SEVERITY = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(LEGAL / "doctrine_matrix.csv")
    m["severity_score"] = m["gap_severity"].map(SEVERITY).fillna(0)
    # unsatisfied or partial = gap
    m["is_gap"] = ~m["satisfied"].isin(["yes"])

    by_scenario = (
        m.groupby("scenario_id")
        .agg(
            scenario=("scenario", "first"),
            n_elements=("element", "count"),
            n_gaps=("is_gap", "sum"),
            mean_severity=("severity_score", "mean"),
            max_severity=("severity_score", "max"),
            critical_gaps=("severity_score", lambda s: int((s == 4).sum())),
        )
        .reset_index()
    )
    by_scenario["inadequacy_index"] = (
        0.4 * (by_scenario["n_gaps"] / by_scenario["n_elements"])
        + 0.4 * (by_scenario["mean_severity"] / 4)
        + 0.2 * (by_scenario["critical_gaps"] / by_scenario["n_elements"])
    )
    by_scenario = by_scenario.sort_values("inadequacy_index", ascending=False)
    by_scenario.to_csv(TAB / "legal_inadequacy_by_scenario.csv", index=False)

    by_regime = (
        m.groupby("regime")
        .agg(
            n=("element", "count"),
            gap_rate=("is_gap", "mean"),
            mean_severity=("severity_score", "mean"),
        )
        .reset_index()
        .sort_values("mean_severity", ascending=False)
    )
    by_regime.to_csv(TAB / "legal_inadequacy_by_regime.csv", index=False)

    plt.figure(figsize=(10, 5))
    plt.barh(by_scenario["scenario_id"], by_scenario["inadequacy_index"])
    plt.xlabel("Inadequacy index (0–1)")
    plt.title("Legal regime fit is worst for multi-parent / economic / negligent cases")
    plt.tight_layout()
    plt.savefig(FIG / "legal_inadequacy_by_scenario.png", dpi=150)
    plt.close()

    # Element failure frequency
    fail = m[m["is_gap"]].groupby("element").size().sort_values(ascending=False)
    fail.to_csv(TAB / "legal_failing_elements.csv")

    summary = {
        "worst_scenario": by_scenario.iloc[0]["scenario_id"],
        "worst_inadequacy": float(by_scenario.iloc[0]["inadequacy_index"]),
        "best_scenario": by_scenario.iloc[-1]["scenario_id"],
        "best_inadequacy": float(by_scenario.iloc[-1]["inadequacy_index"]),
        "top_failing_elements": fail.head(5).to_dict(),
        "finding": (
            "Classic intentional worm (S1) fits CFAA; negligent escape, open-weight "
            "evolution, economic persistence, and multi-parent lineages systematically "
            "break intent, damage, defendant, and causation elements."
        ),
    }
    (TAB / "legal_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
