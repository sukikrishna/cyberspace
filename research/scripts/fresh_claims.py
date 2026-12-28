"""Re-run the main PopWatch analyses on fresh seeds only (seed + 50,000).

Runs any missing fresh suites, then calls the same analysis functions as the main analysis with the raw
directory pointed at outputs/popwatch/raw/fresh/, and saves their findings to
tables/fresh_claims.json for comparison with tables/controls_findings.json.

    python research/scripts/fresh_claims.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fresh_seed_replication as F  # noqa: E402

NEEDED = ["e1_mechanism", "e1_fidelity", "e1_fidelity_more", "e1_fidelity_modes", "e1_tell", "e1_tell_fine",
          "e1_tell_aware", "e1_tell_aware_more", "e1_probe_ablation", "e1_unenforced_twins", "e1_default"]


def main():
    todo = [s for s in NEEDED if not (F.FRESH / f"{s}.pkl").exists()]
    suites = {**F.RP.e1_jobs(), **F.RP.e2_jobs()}
    todo = [s for s in todo if s in suites]
    if todo:
        F.run(todo)
    import analyze_popwatch as A
    import analyze_controls as AC
    A.RAW = F.FRESH
    orig_tab = AC.TAB
    AC.TAB = Path("/tmp") / "fresh_claims"
    AC.TAB.mkdir(exist_ok=True)
    AC.save = lambda *a, **k: None
    for fn in [AC.risk_coverage, AC.fidelity, AC.fidelity_modes, AC.mechanism]:
        try:
            fn()
        except Exception as e:  # report, keep going
            print(f"{fn.__name__} failed on fresh runs: {e!r}")
    json.dump(AC.OUT, open(orig_tab / "fresh_claims.json", "w"), indent=1, default=float)
    print("wrote", orig_tab / "fresh_claims.json", "keys:", list(AC.OUT))


if __name__ == "__main__":
    main()
