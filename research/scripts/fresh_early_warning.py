"""Fresh-seed replication of the early-warning table (scale_N_two_nulls).

Re-runs every suite the table is built from with seeds shifted by 50,000, then applies the
identical analysis (analyze_controls.scale_N_matched) to the fresh runs only, and writes
tables/scale_N_two_nulls_fresh.csv next to the original for comparison.

    python research/scripts/fresh_early_warning.py run
    python research/scripts/fresh_early_warning.py compare
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fresh_seed_replication as F  # noqa: E402

SUITES = ["e1_scale_N", "e1_scale_N_matched", "e1_scale_N_matched_more", "e1_scale_N_matched_small", "e1_scale_N_null_more"]


def compare():
    import analyze_popwatch as A
    import analyze_controls as AC
    A.RAW = F.FRESH
    orig_tab = AC.TAB
    AC.TAB = Path("/tmp") / "fresh_ews"
    AC.TAB.mkdir(exist_ok=True)
    AC.save = lambda *a, **k: None  # no figure from the fresh runs
    AC.scale_N_matched()
    fresh = pd.read_csv(AC.TAB / "scale_N_two_nulls.csv")
    fresh.to_csv(orig_tab / "scale_N_two_nulls_fresh.csv", index=False)
    orig = pd.read_csv(orig_tab / "scale_N_two_nulls.csv")
    cols = ["N", "null", "seeds", "ahead_ews_local", "ahead_ews_local_lo", "ahead_ews_local_hi", "ahead_ews_var", "fpr_ews_local", "p_local_vs_global"]
    m = orig[cols].merge(fresh[cols], on=["N", "null"], suffixes=("_orig", "_fresh"))
    print(m.round(3).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "run":
        todo = [s for s in SUITES if not (F.FRESH / f"{s}.pkl").exists()]
        F.run(todo)
    else:
        compare()
