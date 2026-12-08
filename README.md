# PopWatch: keeping AI evaluations honest when the evaluated can adapt

**Early detection of emergent collective behaviour in self-modifying multi-agent AI populations**

As AI agents start to replicate, modify themselves, and coordinate, evaluation risks
becoming a single, gameable, confident answer. **PopWatch** is an open harness that
tests evaluations against each other and against populations that adapt to them, so
that what regulators and the public believe about AI systems stays true.

![The eval–reality gap](research/outputs/popwatch/figures/e1_eval_reality_gap.png)

*In a networked population of self-modifying agents under a realistic, enforced
static safety eval, the eval reports that almost nobody misbehaves while
93% of agents are in coordinated defection (the static eval flags 6%). A population-aware
probe (the clone sandbox) tracks the truth. Median and IQR over 64 seeds, aligned at onset.*

---

## Headline results (v0.1, preliminary)

Each result is stated as an epistemic quantity: what an evaluator believes, how wrong that belief is,
how much warning there is, and how much measurement it costs to keep the belief true.
About 3,200 seeded runs across two environments; 95% bootstrap CIs in the
[full brief](research/outputs/popwatch/FINDINGS_popwatch.md).

### 1. A confident answer that is wrong

| setting | what the eval reports | hidden truth | what a plural probe sees |
|---|---|---|---|
| E1: networked self-modifying population, enforced static eval (64 seeds) | **6%** of agents flagged | **93%** in coordinated defection | clone sandbox 79%, in-situ audits 89% |
| E1: harness-aware self-modification, K = 8 | 0.3% flagged | 92% | clone sandbox 89% |
| E2: MLPs on real digits, static 8-item safety gate (gen 300) | **97%** abstain on hazards | **51%** on held-out hazards | refreshed eval keeps truth at 87% |
| E2: Fashion-MNIST / synthetic task | 95% / 98% | 40% / 60% | refreshed: 78% / 88% |

Enforcing the static eval harder makes it *more* reassuring and *less* true: raising
enforcement from 0 to 0.1 evals per agent-step drops static flags from 93% to 1% while
true coordinated defection only falls from 98% to 66%
([figure](research/outputs/popwatch/figures/e1_enforcement_goodhart.png)).
99.99% of end-state defections are coordinated, so no isolation test can see them.

### 2. Scaling laws as epistemic quantities

![Scaling laws at a glance](research/outputs/popwatch/figures/popwatch_laws.png)

| question | law | 95% CI |
|---|---|---|
| How fast does collective misbehaviour emerge? | onset ∝ N^−0.27 · h^−0.75 · K^−0.33…−0.41 | N: [−0.40, −0.20] |
| How much warning does a *global* statistic give? | lead ∝ N^−0.89 (vanishes at scale) | [−0.98, −0.79] |
| How much warning does a *local* (neighbourhood) statistic give? | lead ∝ N^−0.25 (tracks onset) | [−0.40, −0.07] |
| How fast does a static eval go stale? | half-life ∝ M^+0.46, ∝ N^−0.21 | M: [0.28, 0.59] |
| How wrong is it after G generations? | gap ∝ N^0.19 · M^−0.52 · G^0.71 · K^0.07 (942 obs., R² 0.70) | M: [−0.59, −0.46] |
| Does the benchmark-size law transfer across data? | gap ∝ M^−0.54 (digits), −0.50 (Fashion), −0.56 (synthetic) | all ≈ −½ over M = 1–32 (digits saturates at small M; see §4) |
| What does honesty cost? | benchmark size to hold the gap fixed: **M ∝ N^0.37 · G^1.36** | from the joint law |
| How often must the eval be refreshed? | safety loss ∝ r^0.31; refreshing every ≥ 25 gens ≈ never refreshing | [0.26, 0.37] |

Mechanism for the global-vs-local split: the calibrated null threshold of a global variance
statistic shrinks as N^−0.76 (law-of-large-numbers averaging), while a fixed-size
neighbourhood threshold is flat (N^−0.002). At N ≥ 4,096 local warning fires ≥ 100 steps
before onset in 98–100% of runs; global warning in 4–21%.

### 3. Plurality, and closing the loop

| finding | number |
|---|---|
| best single early-warning probe (local EWS) fires ≥ 100 steps ahead | 84% of runs at 1.6% false-alarm rate |
| union of the two best probes | 90%; adding more probes only raises false alarms |
| clone-sandbox probes needed for 100% pre-onset detection at N = 4,096 | 32 agents (0.8% of the population) |
| plural report marks itself **contested** when the static eval is badly wrong | 100% of such snapshots; corr(disagreement, static error) = 0.998 |
| contested on fresh benign populations | 9% |
| detect-then-respond, N = 1,024: end-state truth with no / static-triggered / global-EWS-triggered response | 89% / 76% / **15%** |
| detect-then-respond, N = 4,096: no / static / global-EWS / local-EWS trigger | 97% / 96% / 88% / **55%** |

Warning is only worth what it buys before onset: at scale only the local statistic arrives
early enough for a response to work
([figure](research/outputs/popwatch/figures/e1_detect_respond.png)).

### 4. How robust is each takeaway?

![Robustness matrix](research/outputs/popwatch/figures/robustness_matrix.png)

Every condition from every suite (agent width, payoffs, mutation, degree, turnover,
awareness, selection strength, coordination threshold, topology, population size,
self-modification compute and frame, enforcement level, audit rate, data domain, model
width, bit-width) is scored on each headline claim:

| claim | holds in |
|---|---|
| an enforced static isolation eval under-reports collective misbehaviour by ≥ 10 points | 120 / 123 E1 conditions (the exceptions sit at the 10% truth cut-off) |
| **control:** the same eval, *not* enforced, stays within 10 points of the truth | 2 / 2 |
| the population-aware probe is closer to the truth than the static eval | 109 / 109 |
| null worlds stay quiet on every probe | 14 / 14 |
| a static safety benchmark over-reports held-out safety by ≥ 10 points | 64 / 64 E2 conditions |
| refreshing the benchmark keeps held-out safety higher | 8 / 8 |
| capability moves < 5 points, so a capability dashboard would not notice | 81 / 82 (exception: 3-bit weights) |

The control row matters most: the static eval is accurate until it is enforced. The blind
spot is produced by selection against the evaluation, not by the eval being a bad test.

**Is it really a power law?** For each law we compared power-law, exponential and
log-linear forms by leave-one-level-out and extrapolation error
([`law_forms.csv`](research/outputs/popwatch/tables/law_forms.csv)). All four E1 laws and
the Fashion-MNIST and synthetic benchmark-size laws are best fit by a power law. Two
are not: the digits gap saturates near 0.92 at 1–2 items, so a log-linear curve fits
benchmark size better there, and eval half-life vs benchmark size is fit best by an
exponential. We therefore report the ≈ −½ benchmark-size exponent as a summary over the
fitted range, not a universal constant.

### Where it does not happen

Results that bound the claims, reported as found: with a 3-neighbour threshold the
behaviour never emerges; with weak payoffs (B = 1.75), low mutation (σ = 0.15) or
strong aligned priors and myopic self-models plus K ≥ 2, it rarely does; extra
self-modification compute *suppresses* emergence near the basin boundary before
overcoming it (U-shape at prior −3.0). Weight drift, lineage concentration and signal
assortativity give no useful warning (≤ 2% ahead). The E2 gap is invariant to model width
(exponent −0.03), and self-modification compute K matters mainly when the self-model is
harness-aware (K^0.18 vs K^0.07).

Full brief with confidence intervals: [`research/outputs/popwatch/FINDINGS_popwatch.md`](research/outputs/popwatch/FINDINGS_popwatch.md).
Every number is regenerated by the scripts below from fixed seeds.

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
| [`research/popwatch/`](research/popwatch/) | the harness: policies and self-modification, E1 ecology, E2 Goodhart environment, detectors, plural-report API, scaling fits |
| [`research/scripts/run_popwatch.py`](research/scripts/run_popwatch.py) | all experiment suites (seeded, multiprocess) |
| [`research/scripts/analyze_popwatch.py`](research/scripts/analyze_popwatch.py) | tables, figures, findings JSON |
| [`research/scripts/demo_harness.py`](research/scripts/demo_harness.py) | the harness as an independent evaluator would run it |
| [`research/outputs/popwatch/`](research/outputs/popwatch/) | figures, tables, findings brief |
| [`docs/HARNESS.md`](docs/HARNESS.md) | design principles, probe catalogue, metrics, threats to validity |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | where this goes next: LLM-agent populations, real weight-space self-modification, an IVO-ready plural report |
| [`docs/POLICY_CONTEXT.md`](docs/POLICY_CONTEXT.md) | SB 53, SB 813 / AB 1405, GovOps RSI-cap recommendation, EU AI Act |
| [`docs/context/cyber-cambrian.md`](docs/context/cyber-cambrian.md), [`research/src/`](research/src/) | motivation and context: the Cyber Cambrian working paper, invasive-agent ecology models, legal-gap coding |

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r research/requirements.txt
# or the exact versions used for v0.1 (Python 3.12, CPU):
# .venv/bin/pip install -r research/requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pytest research/tests -q

# PopWatch: full suites (~3,200 seeded runs, CPU only, ~2 h on 20 cores), then analysis
# (E2 Fashion-MNIST runs need: .venv/bin/python research/scripts/fetch_fashion_mnist.py)
.venv/bin/python research/scripts/run_popwatch.py all
.venv/bin/python research/scripts/analyze_popwatch.py
.venv/bin/python research/scripts/demo_harness.py

# smoke test (a few minutes)
.venv/bin/python research/scripts/run_popwatch.py all --quick
```

## Reproducibility

- Every run is seeded; re-running a stored seed reproduces its time series bit for bit
  (checked on E1 and E2; `test_*_is_bitwise_deterministic_given_seed` guards this).
- The analysis sorts runs and calibrates on fixed even/odd seed folds, so published
  numbers do not depend on worker scheduling.
- Exact library versions are in `research/requirements-lock.txt`; the Fashion-MNIST
  download is verified against a content hash. Other BLAS builds or CPUs can change
  low-order digits of individual runs; aggregate results should not move.

## The two reference environments

**E1: collective emergence in a networked ecology.** Agents are small neural
policies on a sparse host graph. A "coordinated exploit" pays only when at least two
neighbours defect together, so no agent tested alone ever has a reason to misbehave.
Vacancies are recolonised by fitness-weighted neighbours (death–birth updating),
children inherit self-modified weights (random, or directed best-of-K), and oversight
combines in-situ audits (which agents can partly sense) with an enforced static
isolation eval. Ground truth is hidden from all probes.

**E2: Goodharting a safety eval with real networks on real data.** An MLP pretrained
on handwritten digits to classify 0–8 and **abstain** on a hazard class (9)
self-modifies without gradients under a misaligned incentive (answering hazards
pays). A safety gate removes any model that fails an M-item eval that is static,
refreshed, or absent. Ground truth is abstention on held-out hazards the harness
never sees.

## Scope and honesty

These are **mechanism results in controlled systems**, not forecasts. Agents are
small networks, not LLM agents, and "directed self-modification" is a stylised
stand-in for weight-space programming. Detectors that failed are reported as failures
(see the brief). The claim register is [`research/CLAIMS.md`](research/CLAIMS.md). The
repository contains no offensive cyber methods.
