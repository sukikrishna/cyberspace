#!/usr/bin/env python3
"""Full robust end-to-end suite for API-ceiling + coupled ecology + SIR."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PY = Path(sys.executable)

STEPS = [
    "models_api_ceiling.py",
    "models_api_ceiling_priors.py",
    "models_epidemic_robust.py",
    "models_coupled_ecology.py",
    "models_fair_comparison.py",
    "models_stealth.py",
    "models_dag_evolution.py",
    "models_economy.py",
    "analyze_legal.py",
    "integrate_findings_v2.py",
    "integrate_findings_v3.py",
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
    print("\nROBUST SUITE COMPLETE")


if __name__ == "__main__":
    main()
