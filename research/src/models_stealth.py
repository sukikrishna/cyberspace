"""Eradication pressure selects for stealth phenotypes."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"


def replicate_dynamics(
    days=365,
    eradication_start=60,
    eradication_intensity=0.25,
    loud_r=0.08,
    stealth_r=0.035,
    loud_detect=0.15,
    stealth_detect=0.02,
):
    """Two phenotypes; after eradication_start, detection-driven removal rises."""
    loud = np.zeros(days)
    stealth = np.zeros(days)
    loud[0], stealth[0] = 100.0, 20.0
    for t in range(days - 1):
        erad = eradication_intensity if t >= eradication_start else 0.02
        loud_death = erad * loud_detect
        stealth_death = erad * stealth_detect
        loud[t + 1] = max(loud[t] * (1 + loud_r - loud_death), 0)
        stealth[t + 1] = max(stealth[t] * (1 + stealth_r - stealth_death), 0)
        # soft carrying capacity
        total = loud[t + 1] + stealth[t + 1]
        if total > 1e6:
            scale = 1e6 / total
            loud[t + 1] *= scale
            stealth[t + 1] *= scale
    return loud, stealth


def sweep_eradication():
    intensities = np.linspace(0.05, 0.6, 12)
    rows = []
    for e in intensities:
        loud, stealth = replicate_dynamics(eradication_intensity=e)
        final = loud[-1] + stealth[-1]
        rows.append(
            {
                "eradication_intensity": e,
                "final_loud_share": loud[-1] / max(final, 1e-9),
                "final_stealth_share": stealth[-1] / max(final, 1e-9),
                "final_total": final,
            }
        )
    return pd.DataFrame(rows)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    loud, stealth = replicate_dynamics()
    t = np.arange(len(loud))
    plt.figure(figsize=(9, 5))
    plt.plot(t, loud, label="loud phenotype")
    plt.plot(t, stealth, label="stealth phenotype")
    plt.axvline(60, color="gray", ls="--", label="eradication campaign starts")
    plt.yscale("log")
    plt.xlabel("Day")
    plt.ylabel("Population (log)")
    plt.title("Selection for stealth under human eradication pressure")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "stealth_selection.png", dpi=150)
    plt.close()

    sweep = sweep_eradication()
    sweep.to_csv(TAB / "stealth_eradication_sweep.csv", index=False)
    plt.figure(figsize=(8, 4.5))
    plt.plot(sweep["eradication_intensity"], sweep["final_stealth_share"], marker="o")
    plt.xlabel("Eradication intensity")
    plt.ylabel("Final stealth share")
    plt.title("Stronger takedown → higher stealth fixation")
    plt.tight_layout()
    plt.savefig(FIG / "stealth_fixation_vs_eradication.png", dpi=150)
    plt.close()
    print(sweep.tail(3).to_string(index=False))


if __name__ == "__main__":
    main()
