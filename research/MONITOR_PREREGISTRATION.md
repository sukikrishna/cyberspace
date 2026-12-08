# Black-box monitor: confirmation test (frozen before the runs)

Exploratory result (seeds 60000+, 24 per world, `raw/monitor.pkl`): watching partners (clustering z)
separated the coordination world from controls better than the share of agents exploiting,
200-300 steps before onset (e.g. 300 steps: AUC 0.83 vs 0.71 against matched controls, paired
p = 0.027). Several lead times were inspected, so this is not yet a finding.

Confirmation, fixed before any confirmation run exists:

- Data: fresh seeds 61000+, 48 runs of the coordination world, 24 of each control world, same code and settings.
- Primary test: AUC(clustering z) minus AUC(share exploiting) for the 50-step window ending 300 steps
  before onset, coordination world vs matched controls (same payoffs, coordination impossible);
  one-sided paired bootstrap, p < 0.05.
- Secondary: the same against never-pays controls, and at 200 steps before onset.
- Whatever the outcome, it is reported.

Run: `python scripts/run_monitor.py run --offset 61000 --seeds 24 --signal-mult 2 --out monitor_confirm.pkl`
