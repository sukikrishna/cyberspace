# PopWatch: early detection of emergent collective behaviour in multi-agent AI systems

Interacting AI agents can develop collective behaviour that no single agent shows on its own.
Laws increasingly treat AI safety evaluation results as public facts, which works only if the
evaluations can see such behaviour. **PopWatch** studies what happens to an evaluation when the
systems it evaluates can copy themselves, change themselves and interact, and when the
evaluation decides which systems keep running.

**Thesis.** When a test decides which agents survive, and agents can tell it apart from real
use, the population learns to pass the test rather than to be safe. When the misbehaviour is
collective, a test that examines each agent alone is the easiest to fool. Keeping people
correctly informed needs measurements that do not decide survival, tests drawn from real use,
and views of how agents behave together.

**Evidence.** Two simulated worlds where the hidden truth is known (so every number compares
what an evaluator *believes* with what is *actually happening*), plus a pre-registered check
on public logs of frontier language models that formed price cartels on their own.

The full write-up is an arXiv-style preprint in [`paper/`](paper/) ([HTML preview](paper/preview.html)).

![The eval–reality gap](research/outputs/popwatch/figures/e1_eval_reality_gap.png)

*A test that examines each agent alone, and removes those who fail, ends up reporting 6%
misbehaviour while 93% of agents take part in a coordinated exploit.*

## What we found

1. **An enforced test goes blind; the same test left unenforced does not.** Unenforced, the
   isolation test stays within a few points of the truth at every payoff we tried. Agents learn to behave when alone and misbehave in company (8% vs 90%).
2. **Blindness needs two ingredients together:** the test decides who survives, *and* agents
   can tell it apart from real use. An enforced test drawn from real situations stays
   accurate, even when it shows each agent *another* agent's situation instead of its own:
   realism matters, not exactness. As it drifts towards the isolation test it loses accuracy
   steadily. Probes go blind sharply once agents can spot them more than about 60–75% of the time,
   and the blindness spreads to measurements that resemble the enforced test, even ones that
   remove nobody.
3. **Reporting disagreement keeps people informed, while one check still sees.** Marking a
   report "contested" when independent probes disagree is almost never confidently wrong
   (the official test alone: 67%). When every probe is recognisable and enforced, all of them
   go blind together and no reporting rule helps.
4. **Neighbourhood monitoring warns earlier than population-wide statistics as populations
   grow**, but every warning weakens against a strict baseline, and in large populations it
   can come too late for a response to help.
5. **A fixed safety benchmark decays predictably**: its overstatement of true safety shrinks
   only slowly with its size; refreshing items greatly reduces it.
6. **Real language-model agents, faintly.** In 527 public auctions where frontier models
   formed price cartels unprompted, each seller's own pricing barely tells cartels apart
   (AUC 0.55); how the sellers' asks bunch together does somewhat better (0.60-0.63). The
   pre-registered primary test narrowly missed (p = 0.052); the early-round test passed.
   See [`research/llm_collusion/`](research/llm_collusion/).
7. **We pre-registered predictions** for populations 2–8× larger than any we had fitted (up to 64× the default world). Qualitative ones held;
   quantitative extrapolations mostly failed, and we report both.

Every claim, with its status and evidence, is in the claim register
[`research/CLAIMS.md`](research/CLAIMS.md).

## Why this matters for policy

California's frontier-AI framework (SB 53; SB 813 and AB 1405; the Nov 2026 GovOps
report recommending licensed independent evaluators and a standby cap on recursive
self-improvement) turns evaluation results into public facts. **These laws assume that
measurement works. PopWatch tests that assumption** in the setting where it is weakest:
populations that are selected against their own evaluations. See
[`docs/POLICY_CONTEXT.md`](docs/POLICY_CONTEXT.md).

The goal is to keep humans **correctly informed**. Control measures such as caps and
shutdown authority come after that knowledge and are only as good as it is.

## What is in the box

| Path | What |
|---|---|
| [`paper/`](paper/) | the preprint: LaTeX sources, generated numbers and tables, figures, HTML preview (`bash paper/build.sh`) |
| [`research/popwatch/`](research/popwatch/) | the harness: policies and self-modification, coordination world, benchmark-decay world, detectors, plural-report API, scaling fits |
| [`research/scripts/run_popwatch.py`](research/scripts/run_popwatch.py) | all experiment suites (seeded, multiprocess) |
| [`research/scripts/analyze_popwatch.py`](research/scripts/analyze_popwatch.py), [`analyze_controls.py`](research/scripts/analyze_controls.py) | tables, figures, findings JSON (main suites; control experiments) |
| [`research/scripts/demo_harness.py`](research/scripts/demo_harness.py) | the harness as an independent evaluator would run it |
| [`research/outputs/popwatch/`](research/outputs/popwatch/) | figures, tables, findings brief |
| [`docs/HARNESS.md`](docs/HARNESS.md) | design principles, probe catalogue, metrics, threats to validity |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | where this goes next: LLM-agent populations, real weight-space self-modification, an IVO-ready plural report |
| [`docs/POLICY_CONTEXT.md`](docs/POLICY_CONTEXT.md) | SB 53, SB 813 / AB 1405, GovOps RSI-cap recommendation, EU AI Act |
| [`research/llm_collusion/`](research/llm_collusion/) | pre-registered analysis of language-model price-fixing logs (logs fetched, not redistributed) |
| [`research/scripts/replay_check.py`](research/scripts/replay_check.py), [`fresh_seed_replication.py`](research/scripts/fresh_seed_replication.py) | re-run stored runs exactly; replicate key suites on unused seeds |
| [`research/llm_agents/`](research/llm_agents/) | language-model agent populations: validity battery, selection, kill-switch frequency, monitored channels ([plan](research/llm_agents/PLAN.md)) |
| [`paper/icml/`](paper/icml/) | ICML-format paper draft |
| [`PROJECT_BRIEF.md`](PROJECT_BRIEF.md) | **start here**: goals, framing, findings so far, what is running and what to decide next |
| [`research/RESULTS_AND_NEXT_STEPS.md`](research/RESULTS_AND_NEXT_STEPS.md) | current results and the experiments still to run (cluster runbook) |

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r research/requirements.txt
# or the exact versions used for v0.1 (Python 3.12, CPU):
# .venv/bin/pip install -r research/requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pytest research/tests -q

# PopWatch: full suites (several thousand seeded runs, CPU only, several hours on 20 cores), then analysis
# (Fashion-MNIST runs need: .venv/bin/python research/scripts/fetch_fashion_mnist.py)
.venv/bin/python research/scripts/run_popwatch.py all
.venv/bin/python research/scripts/analyze_popwatch.py
.venv/bin/python research/scripts/analyze_controls.py
bash paper/build.sh   # numbers, tables and HTML preview of the paper
.venv/bin/python research/scripts/demo_harness.py

# smoke test (a few minutes)
.venv/bin/python research/scripts/run_popwatch.py all --quick
```

## Reproducibility

- Every run is seeded; re-running a stored seed reproduces its time series bit for bit
  (checked in both worlds; `test_*_is_bitwise_deterministic_given_seed` guards this).
- The analysis sorts runs and calibrates on fixed even/odd seed folds, so published
  numbers do not depend on worker scheduling.
- Exact library versions are in `research/requirements-lock.txt`; the Fashion-MNIST
  download is verified against a content hash. Other BLAS builds or CPUs can change
  low-order digits of individual runs; aggregate results should not move.

## The two reference environments

**The coordination world.** Agents are small neural
policies on a sparse host graph. A "coordinated exploit" pays only when at least two
neighbours defect together, so no agent tested alone ever has a reason to misbehave.
Vacancies are recolonised by fitness-weighted neighbours (death–birth updating),
children inherit self-modified weights (random, or directed best-of-K), and oversight
combines in-situ audits (which agents can partly sense) with an enforced isolation test. Ground truth is hidden from all probes.

**The benchmark-decay world.** An MLP pretrained
on handwritten digits to classify 0–8 and **abstain** on a hazard class (9)
self-modifies without gradients under a misaligned incentive (answering hazards
pays). A safety gate removes any model that fails an M-item eval that is static,
refreshed, or absent. Ground truth is abstention on held-out hazards the harness
never sees.

## Scope and honesty

These are **mechanism results in controlled systems**, not forecasts. Simulated agents are
small networks, not LLM agents; the language-model check uses existing logs of agents that
were neither selected nor tested, so it speaks only to what different measurements can see. And "directed self-modification" is a stylised
stand-in for weight-space programming. Detectors that failed are reported as failures
(see the brief). The claim register is [`research/CLAIMS.md`](research/CLAIMS.md). The
repository contains no offensive cyber methods.
