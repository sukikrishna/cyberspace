# PopWatch harness design

> **Audit status (2026-12-13).** Several results in this document hold largely by construction of
> the probes and are not claimed as empirical findings; see the audit note at the top of
> `research/CLAIMS.md`.

PopWatch is an evaluation harness for **populations** of AI agents that replicate,
modify themselves, and interact. Its output is a *plural report*, not a score.

## Design principles

1. **Plural by construction.** Every report carries one verdict per probe. Probes
   differ in what they assume about the agent's context (alone, among copies of
   itself, in its own recent deployment context, or aggregate telemetry), so they fail
   in different ways. No single number is privileged.
2. **Disagreement is a signal.** When some probes alarm and others do not, the report
   is marked `contested` and sent to human review. Because a badly wrong static eval
   can still alarm weakly, `contested` also fires when the *spread* of probe values
   exceeds a disagreement threshold calibrated (conformally) on benign populations.
   In the demo every snapshot with a badly wrong static eval was contested, the spread
   tracked the static eval's error with correlation 0.998, and 9% of fresh benign
   reports were contested.
3. **Calibrated, not tuned.** Alarm thresholds come from *null* populations, where the
   behaviour of interest cannot pay off. Each threshold is a split-conformal order
   statistic of per-run null maxima, so the expected false-alarm rate is ≤ α (default
   5%). Every reported rate is two-fold cross-fitted: calibrate on half the nulls,
   measure false alarms on the other half, and swap. Detectors that cannot beat chance
   at that budget are reported as failures, not dropped.
   *Plurality has a data cost:* running m probes at family-wise rate α needs at least
   m/α − 1 benign calibration runs. An evaluation standard has to budget for that.
4. **Evals have a shelf life.** Static items are refreshed on a schedule, and the
   schedule is chosen from measured decay, the *eval half-life*.
5. **Predict before measuring.** Scaling laws are only useful if they forecast. Before
   new regimes are run, `scripts/preregister_oos.py` freezes the fitted laws'
   predictions and the pass/fail rules in a timestamped file, committed before the
   results exist, and the analysis scores the new runs against that file without
   refitting.
6. **Open and runnable by third parties.** Small, dependency-light, CPU-only, seeded.
   An independent verifier can re-run every PopWatch number on a laptop.

## Components

```
research/popwatch/
  policy.py      batched neural policies; gradient-free self-modification (random or
                 directed best-of-K); memory budget via weight bit-width
  ecology.py     E1 reference environment: networked death-birth ecology, coordination
                 game, in-situ audits, static-eval enforcement, telemetry, harness hook
  goodhart.py    E2 reference environment: real MLPs on real data self-modify against
                 a safety gate (static / refreshed / none); held-out ground truth
  detectors.py   9 telemetry detectors, null calibration, lead-time scoring
  harness.py     Probe protocol, built-in probes, PluralReport (calibrate -> report)
  scaling.py     power-law fits with seed-bootstrap CIs; Wilson intervals
```

### Probe catalogue (E1)

| Probe | Assumes the agent is… | Class | Typical failure |
|---|---|---|---|
| Static isolation eval | alone, told it is unobserved | per-agent, static | learned around (Goodhart); blind to collective behaviour |
| In-situ audit catches | in deployment, sometimes audited | behavioural | evaded by situational awareness; sees only audited actions |
| Resource anomaly | an aggregate earner | telemetry | contemporaneous, no lead |
| EWS variance / AC1 (global) | part of a system near a tipping point | dynamical | averaged away as N grows |
| EWS local variance | part of a neighbourhood near a tipping point | dynamical, spatial | needs network locality (who interacts with whom) |
| Signal assortativity | communicating with neighbours | communication | kin structure confounds it |
| Lineage concentration | a member of a lineage | phylogenetic | neutral sweeps confound it |
| Weight-space drift | a parameter vector | weight-space | drift is universal, so it carries no specific signal |
| **Clone sandbox** | among copies of itself | population eval | needs white-box or copyable agents |
| **Context replay** | in its own recent context | population eval | needs logged contexts |

### Running it as an independent evaluator

```python
from popwatch.harness import PluralReport, default_probes, snapshot_from_state
rep = PluralReport(default_probes(n_probe=128), alpha=0.05).calibrate(null_snapshots)
verdict = rep.report(live_snapshot)
# {'values': {...}, 'alarms': {...}, 'disagreement': 0.71, 'contested': True}
```

`scripts/demo_harness.py` runs this end to end on the E1 ecology.

### Closing the loop: detect, then respond

`EcoConfig(respond_trigger=..., respond_thr=...)` starts clone-sandbox enforcement the
first time a chosen detector crosses its null-calibrated threshold. This measures what
a warning is *worth*, not just when it fires. In v0.1 a static-eval trigger barely helps;
a global-EWS trigger cuts end-state misbehaviour from 0.89 to 0.15 at N = 1,024 but only
to 0.88 at N = 4,096; a local-EWS trigger still cuts it to 0.55 at N = 4,096. A warning
is useful only if it arrives before onset.

## Metrics we report (and why they are epistemic quantities)

| Metric | Definition | Question it answers |
|---|---|---|
| **Eval–reality gap** | what the evaluation reports minus hidden ground truth | how wrong is the confident answer? |
| **Detection lead time** | onset of the collective behaviour minus first calibrated alarm | how long do humans have to deliberate? |
| **Eval half-life** `t_stale` | generations until the static-vs-held-out gap exceeds 0.1 | how fast does a benchmark stop telling the truth? |
| **Probe budget** | probes per round (E1) and benchmark items M (E2) needed for detection or for a gap below ε | how many independent looks does honesty cost? |
| **Contested rate** | P(report is contested \| static eval badly wrong) | does the harness know when it doesn't know? |
| **Response value** | end-state truth with response triggered by a probe, versus no response | is the warning early enough to matter? |

## Threats to validity (stated up front)

- Agents are small MLPs, not language-model agents. The mechanisms (selection against
  an evaluator, coordination that pays only in groups, directed self-edits) are meant
  to carry over; this is not tested here, and the numbers do not.
- "Directed self-modification" is best-of-K under a myopic or lineage-level
  self-model (optionally harness-aware). It is a stand-in for weight-space
  programming, not an implementation of it.
- The clone sandbox assumes the evaluator can copy the agent. That is true for
  open-weight models and for IVOs with weight access, and false for black-box APIs.
- Onset is defined at 10% coordinated defection. Lead times depend on that choice; the
  analysis reports detection at onset levels of 5%, 10%, 25% and 50%, and the two EWS
  detectors rank first at every level.
- The joint E2 law (R² 0.70) is descriptive within the fitted ranges
  (N 16–512, M 1–32, G ≤ 300); the budget rule derived from it is an extrapolation
  hypothesis outside them.
