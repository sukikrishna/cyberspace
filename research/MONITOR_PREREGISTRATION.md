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

## Outcome (2026-12-09): not confirmed

Fresh seeds (61000+; 48 coordination runs, 33 reached onset; 24 per control world),
`tables/monitor_confirm_auc.csv`, `figures/monitor_confirm.png`.

- Primary (300 steps before onset, vs matched controls): AUC clustering 0.68 vs share exploiting
  0.76; difference -0.08 [-0.17, 0.02], one-sided p = 0.95. **Not confirmed.**
- Secondary: never-pays controls at 300 steps, -0.08 (p = 0.94); 200 steps, +0.02 to +0.04 (p = 0.31-0.41).
- Not pre-specified: at 100 steps the group view is ahead against both controls (+0.05 to +0.07, p = 0.014).

Reading: the exploratory edge 200-300 steps out was noise from a small sample. Partner
clustering is also high in control worlds (median z about 2.6-2.9, z > 3 in 42-48% of windows),
because copies sit next to their parents, so clustering alone is not evidence of coordination.
