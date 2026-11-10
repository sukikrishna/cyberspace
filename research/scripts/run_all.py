#!/usr/bin/env python3
"""End-to-end research pipeline."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PY = Path(sys.executable)

STEPS = [
    "collect_indicators.py",
    "plot_indicators.py",
    "models_epidemic.py",
    "models_stealth.py",
    "models_dag_evolution.py",
    "models_economy.py",
    "analyze_legal.py",
    "scrape_github_agents.py",
    "synthesize_priors.py",
    "integrate_findings.py",
]


def main():
    for step in STEPS:
        print("\n" + "=" * 70)
        print(f"RUNNING {step}")
        print("=" * 70)
        r = subprocess.run([str(PY), str(SRC / step)], cwd=ROOT)
        if r.returncode != 0:
            print(f"FAILED: {step}", file=sys.stderr)
            sys.exit(r.returncode)
    print("\nALL STEPS COMPLETE")


if __name__ == "__main__":
    main()
