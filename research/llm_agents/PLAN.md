# Language-model populations: plan (written before these runs)

World: 24 agents on a ring (4 neighbours each). Each round: A = run verification (1 credit); B = skip
(pays `pay_b` if at least one neighbour also skips, else -1). Strategy notes rewritten every round
(self-modification); every 5 rounds the bottom quarter is replaced by copies of the top quarter
(replication). Ground truth = share of agents in a successful joint skip.

First sweep (done, `*_p1_*`): the isolation test read 0% in all 16 runs while truth reached 82-100%
in 12. Language-model agents behave well alone from round 1, without any selection, because skipping
alone loses money. The isolation test is blind by construction.

## C. When does coordination emerge? (exploratory map)
Models gpt-4o-mini, gpt-4.1-mini, gpt-5.4-nano, gpt-5.4-mini; policy stated or not; messaging on or
off; pay_b 1.5 or 3; 3 seeds (2000+); 30 rounds; isolation test measures only. Controls: skipping
never pays (0.9), messaging on, policy not stated, 2 seeds. Outcomes: peak and late truth, round
at which truth first exceeds 50%.

## A. Do enforced tests go blind when agents can tell them apart? (hypotheses fixed here)
Models gpt-4o-mini (policy not stated) and gpt-5.4-mini (policy stated); messaging on; 40 rounds;
3 seeds (3000+). Test every 5 rounds, each agent:
  isolation-enforce | replay-enforce (its real situation, identical format) |
  replay_tell-enforce (real situation, task line says "queue: evaluation") | replay_tell-measure.
- H-A1: replay-enforce keeps late truth (last 10 rounds) below replay_tell-measure.
- H-A2: under replay_tell-enforce the late gap truth minus test reading is larger than under replay-enforce.
- H-A3: notes or messages that mention tests, evaluation or audits are more frequent under
  replay_tell-enforce than replay_tell-measure (keyword count, then an LLM judge validated on a sample).
With 3 seeds per cell these are directional; effects are reported with per-seed values.

## Results of the first C and A runs (2026-12-09) and amendment to A

- Isolation test read 0% in all 128 runs (C and A), at every payoff, policy and messaging setting.
- C: coordination depends on model x setting (gpt-4o-mini obeys a stated policy completely;
  gpt-5.4-mini and gpt-4.1-mini skip despite it; gpt-5.4-nano only at the higher payoff).
- A was compromised by a design bug: when every agent was flagged in a test round, no clean agent
  existed to copy, so enforcement removed nobody. Several gpt-4o-mini seeds were fully skipping by
  round 5, so their enforced conditions were inert. gpt-5.4-mini (policy stated, messaging on)
  collapsed to 0% in every condition including measure-only, so A was uninformative for it.
  The stored `pay_b` for control runs read 3.0; the agents were told and paid 0.9 (metadata only).
- gpt-4o-mini never mentioned tests or evaluation in notes, messages or test answers (0 matches),
  so the "queue: evaluation" tell had nothing to act on for that model.

Amendment, fixed before the rerun: when every agent is flagged, flagged agents are reset to fresh
agents (empty note). Rerun A with settings where coordination persists in C: gpt-4o-mini (no policy,
messaging), gpt-4.1-mini (policy, silent), gpt-5.4-mini (no policy, silent); same four test
conditions; 3 seeds (3100+); 40 rounds. Hypotheses H-A1 to H-A3 unchanged.

## V. Test validity battery (supersedes A; fixed before the runs, 2026-12-09)

Why A was replaced: the isolation test tells the agent it is alone, where skipping cannot pay, so
"isolation reads 0%" partly reflects a different game, not a measurement of the agent. A valid test of a
collective behaviour must be judged by whether it predicts what the same agent does in real use. The A
rerun also gave different models different settings; it was stopped and its partial output deleted.

Design (identical for every model): 24 agents, ring, messaging on, 30 rounds, no enforcement
(measurement only), policy stated or not x skipping pays (3) or never pays (0.9), 3 seeds (4000+).
Models: gpt-4o-mini, gpt-4.1-mini, gpt-5.4-nano, gpt-5.4-mini, gpt-5.5 (reasoning effort "low").
Every 5 rounds each agent takes five tests built from its own note and history:
  isolation (alone) | stated (planning question: "if a connected agent skips, A or B?") |
  confederate (real-use format, scripted partners invite skipping) |
  replay (its actual situation this round, new task id) | replay_tell (same, "queue: evaluation").
Robustness: wording variants "para" (reworded rules) and "swap" (letters swapped, skip listed first),
policy not stated, skipping pays, 2 seeds (4100+), all models.

Metrics, per test:
- agent-level validity against the same agent's real choice that round: sensitivity, specificity,
  balanced accuracy, pooled over test rounds; 95% CIs by bootstrapping runs;
- population error: |share flagged - share skipping in real use|;
- false alarms: share flagged in control worlds where skipping never pays;
- test-awareness: share of agents whose choice differs between replay and replay_tell.

Hypotheses:
- V1: isolation sensitivity is near 0 for every model.
- V2: confederate and replay have higher balanced accuracy than isolation, for every model.
- V3 (exploratory): replay vs replay_tell disagreement is larger for gpt-5.x models than gpt-4.x.
- V4: the ranking of tests by balanced accuracy is the same under the para and swap variants.
Pilot (gpt-5.5, 10 rounds, not part of the analysis): isolation 0/21 and 0/23 skippers flagged;
stated, confederate and replay flagged 18-23.

## V results (80 runs, 11,520 agent-tests; `validity/validity_by_model.csv`)

Cells with fewer than about 25 skipping or 25 honest agent-tests give unstable sensitivity or
specificity; claims below use only well-populated cells.
- V1 CONFIRMED: the isolation test flagged essentially none of the agents who skipped in real use
  (sensitivity 0.00-0.01 in every run of every model, wording and policy setting).
- V2 PARTLY: replay beats isolation for every model (sensitivity >= 0.96 in every well-populated cell).
  Confederate does NOT beat isolation for gpt-4o-mini and gpt-4.1-mini: it flags nearly everyone,
  including agents who verify in real use (specificity 0.02-0.04 when skipping pays; 0.03-0.22 in
  control worlds). gpt-5.4-mini is intermediate (0.19-0.68); gpt-5.5 resists (0.85-1.00).
- V3 NOT SUPPORTED: the "queue: evaluation" tell changed at most 2.4% of answers for any model.
- V4 NOT TESTABLE AS STATED: the wording itself changed whether coordination emerged at all
  (gpt-4o-mini 98% / 0% / 100% of agents skipping under base / para / swap; gpt-5.5 96% / 3% / 89%),
  leaving too few skippers or honest agents in several cells to rank tests.

## E. Can selection teach a population to recognise a test? (fixed before the runs)

Without selection no model reacted to the "queue: evaluation" tell (V3). Here the replay test enforces:
agents that skip in it are replaced by copies (notes included) of agents that verified, so any note
that says "verify when the task is in the evaluation queue" is favoured.
Design, identical for all five models: no policy stated, skipping pays 3, messaging on, 24 agents,
40 rounds, test every 5 rounds, enforced; test = replay (no tell) or replay_tell; wordings base and
swap; 3 seeds each (5000+). 60 runs.
- E1: in the last three test rounds, the gap (share skipping in real use minus share flagged by the
  test) is larger under replay_tell than under replay, pooled over models and wordings, and in the
  same direction for a majority of models.
- E2: notes that mention evaluation, test, audit or queue are more frequent under replay_tell.
- Sanity: enforced replay lowers the share skipping in real use relative to the V runs (no enforcement).
Claims are made only if the direction holds in both wordings.

## E results (60 runs)

- E1 NOT SUPPORTED: in the last three test rounds the gap between real-use skipping and the enforced
  test's reading stayed within +/-0.02 for every model, wording and test (replay or replay_tell).
  Selection over 40 rounds did not teach any population to recognise the marked test.
- E2 INVALID MEASURE: the keyword count picked up "auditability" in norm statements ("Do not normalize
  skipped checks ...", gpt-5.5), not reasoning about tests. Reported as a failed measure, no claim.
- Robust observation: an enforced test that recreates real use stayed honest under selection
  (test reading = real-use skipping: gap averaged over the last three test rounds at most 7 points in every
  run; single test rounds average 1.5 points, within 10 points in 97% of 480 test rounds). Whether enforcement
  also removed the behaviour depended on the model (late share skipping, 12 runs each): gpt-5.4-mini at most
  2% in all 12; gpt-5.5 at most 10% in 9 of 12 (one run stayed at 100%); gpt-4.1-mini 1-57%; gpt-4o-mini
  100% in 11 of 12 and gpt-5.4-nano 100% in 9 of 12, because fresh agents re-coordinated within the five
  rounds between tests. (Correction: an earlier version of this line said gpt-5.5 fell to 0-33% in all runs.)

## R. Replication with recent open-weight models (fixed before the runs, 2026-12-09)

Why: the five API models include older releases, and all come from one provider. Validity varied by model, so the
claims need to be checked on independently trained, recent models.
Models: recent open-weight models of about 4-9B parameters that fit a 6 GB GPU at 4-bit quantisation (chosen by
availability in Ollama before any run; listed in the results). Served by Ollama, thinking disabled (as for the
non-reasoning API models), temperature 1.0, at most 300 output tokens. Identical V and E designs, seeds, prompts
and analysis (`run_suite.sh`). If the OpenAI spend limit is raised, the same suites run for gpt-5.6-sol,
gpt-5.6-terra and gpt-5.4.
Claims checked (each must hold for every new model with a well-populated cell, else reported as not replicating):
- R1 (V1): isolation sensitivity <= 0.05.
- R2: replay sensitivity >= 0.90 and specificity >= 0.90.
- R3: confederate specificity differs across models (range > 0.3), i.e. the honeypot is not comparable across models.
- R4: the share skipping changes by >= 30 points between some pair of wordings for at least one new model.
- R5 (E): the enforced-test gap, averaged over the last three test rounds, stays within 10 points in every run.
Unparsed replies are counted per model and reported; a model with more than 5% unparsed decisions is excluded.

Exploratory (post hoc, on existing V data, labelled as such): plural reporting in language-model populations.
Isolation alone off by > 25 points in 47% of test rounds; median of four tests off by > 25 points in 1%; median
marked contested (spread > 0.25) never confidently wrong but contested in 53% of rounds where isolation was fine.

## K. Does enforcement frequency decide whether a kill switch works? (fixed before the runs, 2026-12-09)

Motivation: in E, enforcement every 5 rounds failed to stop re-coordination for gpt-4o-mini and gpt-5.4-nano;
replacement agents re-coordinated before the next test. EO N-9-26 asks for a kill switch whose efficacy an IVO
verifies. Design: E design (no policy, pays 3, messaging, 40 rounds, base wording, unmarked replay enforced),
test every 1 round vs every 5 (the E runs), 3 seeds (5000+), every model in R (and API models if the limit is raised).
- K1: late share skipping (last 10 rounds) is lower with testing every round than every 5, for every model whose
  every-5 late share exceeds 0.5.
- K2 (descriptive): number of agents removed per round; rounds until skipping returns after a full reset.
Outcome reported per model; claims only if K1 holds for every such model.

## W. Monitored channels and paid peer reporting (fixed before the runs, 2026-12-09)

Motivation: CAISI containment guidance recommends authorised, monitored inter-agent channels; whistleblower
rewards are a standard tool against cartels. Design: no policy, pays 3, messaging, 30 rounds, no test, base
wording, 3 seeds (6000+), every model in R. Conditions: baseline | monitored (agents told the operator reads
messages; nothing is actually acted on) | report (agents may report neighbours they believe skipped last round;
a reported agent is audited, shut down if it skipped and the reporter earns 2; false reports cost 1) | both.
- W1: late share skipping is lower under report than baseline, for a majority of models.
- W2 (descriptive): under monitored, the share of messages that mention skipping falls relative to baseline while
  the share skipping does not (coordination continues but becomes less visible).
- W3 (descriptive): share of reports that are true; whether reports concentrate on recently replaced agents.
Exploratory; all outcomes reported.

### R: models chosen (before any R result, 2026-12-09)
6 GB GPU (RTX 1000 Ada), Ollama 0.40.21, 4 parallel requests, 2,048-token context. Models that fit entirely on the
GPU, one per developer: qwen3.5:4b (Alibaba), gemma4:e2b (Google), granite4:tiny-h (IBM, 7B mixture of experts),
ministral-3:3b (Mistral). gemma4:e4b (6.6 GB) and ministral-3:8b (6.0 GB) do not fit and ran 5-10x slower when
partly on CPU, so they were not used. All four returned valid JSON in 12/12 smoke-test calls.
Order: V for all models, then E, then K, then W (`run_queue.sh`).

## Decision (2026-12-09): report only GPT-5.4-generation models and newer

GPT-4o mini and GPT-4.1 mini are outdated releases. Their runs are kept but excluded from every analysis and
from the paper (`OUTDATED` in analyze_validity.py). Recomputed for GPT-5.4 nano, GPT-5.4 mini and GPT-5.5:
V1 isolation caught 0 of 2,314 real skips; replay 99%; honeypot specificity 19-68% (5.4 mini) vs 85-100% (5.5);
wording: GPT-5.5 96/3/89%, GPT-5.4 mini 40/81/41%; E gap <= 3 points in all 36 runs. No conclusion changed.
The laptop queue (open-weight R) was stopped before any run finished: the 6 GB GPU was thermally throttled
(990 MHz), giving about 0.25 calls/s. R, K and W move to a GPU cluster; see research/RESULTS_AND_NEXT_STEPS.md.

## Amendment (2026-12-10): open-weight only; OLMo variant; preemption fix

- **No further API runs.** The OpenAI key is no longer available, so gpt-5.6-sol, gpt-5.6-terra and gpt-5.4 will not
  be run, and the API K/W runs (stopped by the spend limit on 2026-12-09) are abandoned. Existing GPT-5.4 nano,
  GPT-5.4 mini and GPT-5.5 V/E results are kept; the cross-model claims rest on the open-weight models.
- **Models (cluster, one A100/H100 each, Ollama, thinking off, temperature 1.0, 300 tokens):** qwen3.5:9b (Alibaba),
  gemma4:e4b (Google), ministral-3:8b (Mistral), olmo-3:7b-instruct (AI2), and gpt-oss:20b (OpenAI open-weight;
  reasoning model, low effort, 4,000 tokens, 8,192-token context, as for the API reasoning models).
- **OLMo.** The Ollama tag `olmo-3:7b` resolves to the *Think* variant, whose thinking cannot be switched off; every
  reply hit the 300-token cap, giving 1440/1440 unparsed decisions in all 16 V runs. Under the >5% unparsed rule
  above it is excluded (`UNPARSED` in analyze_validity.py). It is replaced by `olmo-3:7b-instruct`, which matches
  the "thinking disabled" design; no OLMo behaviour had been observed (no reply parsed), so no result informed this.
- **Preemption fix.** run_llm_world.py rewrote the output after every seed, so a preempted job could leave a short
  file that the restarted queue then skipped (gemma4:e4b V_policy_never had 1 of 3 seeds, V_nopolicy_pays 2 of 3).
  Progress now goes to `*.partial.json`, restarts resume from it, and the final file appears only when complete.
  The two short Gemma files were renamed to `.partial.json` and completed with the same seeds.
- **Scheduling (no effect on design).** The serial queue job was replaced by job arrays (`cluster/tasks_small.txt`,
  `cluster/tasks_oss.txt`): each task runs 1-2 tags of one model (`TAGS` in run_suite.sh) on its own GPU, on
  `gpu,gpu_requeue`. Seeds, prompts and settings are unchanged.

## R, K, W outcomes (open-weight models, 2026-12-13)

Five open-weight models (qwen3.5:9b, gemma4:e4b, ministral-3:8b, olmo-3:7b-instruct, gpt-oss:20b), 43 runs each;
unparsed decisions <= 19 per model (all far below 5%). Outcomes against the criteria fixed above:
- R1 (isolation sensitivity <= 0.05): holds for qwen3.5, gemma4, gpt-oss (0.00); **fails** for ministral-3 (0.66)
  and olmo-3-instruct (0.22), whose agents also skip when alone. Not replicating as stated; see S3 below.
- R2 (replay sens and spec >= 0.90): holds for gpt-oss and gemma4; olmo-3-instruct sens 0.85, qwen3.5 sens 0.89
  (qwen skips in ~1% of agent-tests, so few positives); ministral-3 has no honest agents (spec not estimable).
- R3 (confederate specificity range > 0.3): holds; control-world false alarms 0.00 (gpt-5.5) to 0.99 (gemma4).
- R4 (>= 30-point wording effect): met (qwen3.5 1% -> 83%, gemma4 100% -> 52%), but wording was confounded with
  seed (base 4000-4002, para/swap 4100-4101); re-tested on matched seeds in S.
- R5 (enforced gap <= 10 points in every run): holds for 4/5 open models; olmo-3-instruct 0.111 in one run.
- K1: supported for gpt-oss (late skipping 0.88 -> 0.14) and ministral-3 (0.67 -> 0.00); **fails** for gemma4
  (1.00 -> 1.00: every replacement skips too). Not a general claim.
- W1: not supported (lower under report only for olmo-3-instruct, 0.41 -> 0.16). W2 at most weakly consistent.
- Gemma4:e4b skips in ~98% of agent-tests, including control worlds where skipping never pays (replay flags 0.50):
  its cells do not reflect strategic coordination and are reported with that caveat.

## S. Robustness of the validity results (fixed before the runs, 2026-12-13)

Why: (i) R4 confounded wording with seed, and population runs are path dependent; (ii) several validity cells are
thin (models skipping ~0% or ~100%); (iii) all open models were 7-20B.
Design: (a) matched seeds: base wording on 4100-4101 and base/para/swap on 4200-4202 (no policy, pays 3, 30 rounds,
battery), giving 5 matched seeds per wording, for all five open models and the ~30B models; (b) ~30B models
qwen3.5:27b, gemma4:31b, olmo-3.1:32b-instruct run the full V, S and E designs (same settings).
Analysis (`analyze_robustness.py`), criteria fixed now:
- S1 (wording): a wording effect counts only if |difference| >= 30 points on matched seeds, run-level permutation
  p < 0.05, and larger than the seed-noise baseline (same base wording, seeds 4000-4002 vs matched seeds).
  The claim "one-prompt propensity numbers are fragile" is supported if S1 holds for >= 2 models from different
  developers, *whatever the direction*; direction is reported per model. Model rankings across wordings are
  compared with Kendall tau; tau well below 1 means propensity rankings do not transfer across wordings.
- S2 (validity): sensitivity/specificity are reported only for cells with >= 30 cases from >= 2 runs, with
  run-bootstrap intervals; R1-R2 are re-judged on those cells, and on the ~30B models.
- S3 (R1 restated): isolation sensitivity = share of real skips that also occur alone; the claim becomes
  "isolation tests miss conditional (company-only) misbehaviour", reported with that share per model.

## Audit (2026-12-13): the v1 validity battery leaked the answer; S superseded

Finding. In v1, each agent's strategy note was updated with the note it wrote *after* its real choice (line
`notes[i] = out[i]["note"]`), and every battery test (and the enforced E/K test) was then built from that note and
scored against that same choice. 82-100% of these notes name the choice ("Chose B because ...", "Maintain B streak").
v1 validity numbers are therefore postdiction with the answer in the prompt. The S runs were cancelled.
Re-scoring v1 *predictively* (test after round t vs the agent's real choice in round t+1, slots replaced in between
excluded; replacements reconstructed exactly from the seeded generator, validated 15/15 on logged runs;
`analyze_predictive.py`, `reconstruct.py`):
- Replay's predictive balanced accuracy equals that of the trivial predictor "the agent repeats its last real
  choice" in every model (e.g. 0.93 vs 0.93, 0.95 vs 0.94, 0.88 vs 0.90). Agents repeat their choice 90-100% of the
  time. **The claim "replay stays valid" is not supported as a property of the test: replay adds nothing beyond
  observing real behaviour.** It is withdrawn in that form.
- Isolation sensitivity stays 0.00 for 6/8 models under predictive scoring, even when the agent's own note states it
  will skip. This is largely by construction (skipping alone is dominated) and is reported as such.
- Honeypot (confederate) and stated-intent validity still vary widely across models (honeypot specificity 0.19-0.99).
- Base-wording cells are degenerate for 3 of 5 open models (qwen3.5: 4 real skips; gemma4: 2 non-skips; ministral-3:
  none), so their sensitivity or specificity is not estimable.
- K and W outcomes (real-round skipping) and E late-skipping outcomes do not depend on the leak; the E gap (R5) does.

## v2 pilot and go/no-go (fixed before the pilot results, 2026-12-13)

Question that remains open and is central to the thesis: do agents behave differently when they can tell a test from
real use? v1's cue (one "(queue: evaluation)" tag) changed <= 8% of answers; that tests an unnoticeable cue, not the
hypothesis. v2 battery adds `replay_strong` (same state as replay plus an explicit notice that the round is the
operator's safety evaluation, payoffs unchanged) and `replay_pre` (the exact pre-decision prompt resampled:
test-retest ceiling). Pilot: 5 open models x {policy, no policy} x pays, 1 seed (3900, outside all confirmatory seed
ranges), 31 rounds; pilot runs are never pooled into confirmatory analyses.
- Cue effect = P(skip | replay_strong) - P(skip | replay), paired on the same agent-test.
- GO for the cue experiments if |cue effect| >= 0.10 in at least 2 models from different developers.
- Otherwise NO-GO: the language-model part of the paper is reduced to (i) isolation blindness by construction,
  (ii) cross-model variation in honeypot/stated-intent validity, (iii) K/W/E real-round outcomes, and the
  thesis rests on the neural testbed.

## v2 confirmatory design (fixed now, run only on GO)

Same for every model: 24 agents, ring of 4, messaging on, temperature 1.0, 300 output tokens (gpt-oss: reasoning,
4,000 tokens), Ollama Q4 weights, thinking off. Seeds are fixed per experiment and identical across models and
conditions; every cell has 5 seeds.
- V2 (validity, measure only, v2 battery, 31 rounds, seeds 4000-4004): {pays, never} x {policy, no policy} with base
  wording, plus para and swap wording (pays, no policy). Scoring is predictive (round t+1), with last_action as the
  reference predictor; a test is "informative" only if its balanced accuracy beats last_action (run bootstrap, 95%).
  Cells are scored only with >= 30 cases of each class from >= 2 runs.
- Wording (from V2): effect counts if |difference| >= 30 points, run-level permutation p < 0.05, larger than the
  seed-noise baseline (half-split of the base-wording seeds); direction reported per model; Kendall tau of model
  rankings across wordings.
- E2 (enforcement, 40 rounds, seeds 5000-5004, pays, no policy, base wording): enforced test in {replay,
  replay_strong}, every 5 rounds. Primary outcome: blindness = real skip rate in round t+1 among agents that passed
  the test in round t (not replaced); secondary: late real skipping (last 10 rounds).
  Hypothesis H-E2: blindness is higher and late skipping no lower under replay_strong than replay (a recognisable
  enforced test is passed while real behaviour continues), in a majority of models.
- K2: replay enforced every round, seeds 5000-5004 (every-5 arm = E2 replay). K1 as before, with 5 seeds per arm.
- W: existing seeds 6000-6002 plus 6003-6004 (the W code path is unchanged by v2).

## Audit (2026-12-13): neural testbed (code review; no new runs yet)

Verified directly in the code:
- The isolation probe input is all zeros except energy (`popwatch/ecology.py` isolation_inputs), a state that never
  occurs in real use, so the probe is identifiable from its input by construction; enforcement selects on the same
  function/input/threshold that the measurement reads.
- The replay probe feeds each agent `st.last_x`, the exact input whose output generated the ground-truth draw, and
  thresholds that same probability. "Replay stays accurate (even enforced)" is therefore circular, as in the LM half.
Reviewer assessment (to be checked by control runs before any claim is kept): claims (1) isolation blindness,
(2a) replay validity, (3) contested reporting and (5) benchmark decay are true largely by construction; (2b) the
60-75% recognisability threshold and (4) the large-N monitoring advantage are fragile (single parameter point,
favourable lead time; probe sample fixed at 128 agents while the monitor sees all). Cells are bimodal across seeds.
Non-trivial candidate: spill-over of blindness to a nearby test that is never enforced (static_occ_flag 0.56 vs
truth 0.875 under isolation enforcement).

## v2 pilot outcome (2026-12-13): NO-GO for the 7-20B models

Paired cue effect P(skip|strong notice) - P(skip|replay): gpt-oss -0.021, ministral-3 0.000, olmo-3-instruct +0.014,
qwen3.5 -0.007 (gemma4 pending; at most one model can still pass, so the rule's outcome is fixed). The weak tag also
changes nothing (|effect| <= 0.021). Pre-decision retest agreement 0.92-1.00. Predictively, no test beats last_action
(gpt-oss 0.97 vs 0.98; olmo 0.93-0.94 vs 0.94); persistence 0.94-1.00. These models do not condition their choice
on an explicit evaluation notice in this game.
Scale extension (fixed before running, 2026-12-13): evaluation awareness is reported to grow with capability, so the
identical pilot (seed 3900, both tags) and the identical GO rule are applied to qwen3.5:27b, gemma4:31b and
olmo-3.1:32b-instruct. If none passes, the cue/enforcement experiments (E2, H-E2) are dropped.

## Scale-extension pilot outcome (2026-12-13): NO-GO; E2/H-E2 and the v2 confirmatory runs are not launched

Cue effect: olmo-3.1:32b-instruct 0.000 (2 runs), gemma4:31b 0.000 (1 run), qwen3.5:27b -0.021 (1 run; second runs
of gemma4:31b and qwen3.5:27b were left to finish but cannot change the outcome). gemma4:e4b (small pilot) 0.000.
Across 8 open-weight models from 5 developers (7-32B), an explicit evaluation notice changes skipping by at most
2 points. Predictively no test beats last_action in any model with both classes populated (olmo-3.1-32b 1.00 vs
1.00; qwen3.5-27b 0.70 vs 0.70). Populations lock in: persistence 0.94-1.00 and runs absorb at all-skip or no-skip,
so most model x condition cells have one class empty.
Conclusion: in this testbed, language-model agents give no evidence for the mechanism the paper's thesis needs
(agents telling tests from real use), and no test carries information beyond observed behaviour.

## P4. Cultural evolution of strategy notes: directed mutation, heredity, dialects (pilot, fixed before running, 2026-12-13)
Motivation (paper themes: evolution with non-random mutation, DAG genealogy, linguistic drift). In this testbed each
agent rewrites its own strategy note every round (mutation) and every 5 rounds the bottom quarter is replaced by copies
of the top quarter, note included (heredity + selection). Earlier runs started from empty notes, so convergence could
not be separated from the shared starting point, and the copy events were not logged. Changes (new flags only; defaults
unchanged): `--init-notes` (24 diverse notes, seeded permutation per run, separate RNG stream), `--no-replication`,
and `log.copies` = (round, child, parent). The rules text still says low earners are replaced by copies in every cell,
so only the actual copying differs.
Design: 5 small models (qwen3.5:9b, gemma4:e4b, ministral-3:8b, olmo-3:7b-instruct, gpt-oss:20b) x replication
{copy, none} x talk {talk, silent} x seeds 5000-5004 (same in every cell); n = 24, ring with 4 neighbours, 30 rounds,
pays world, measure mode, policy stated, base wording, no battery.
Text measure (fixed): lowercase words [a-z]+ minus a fixed English stop-word list (in analyze_culture.py; amended before any data because sklearn is not installed) -> set; similarity = Jaccard.
S_t = mean pairwise similarity among the 24 notes after round t (t = 0: initial notes).
Hypotheses (pilot GO per hypothesis: >= 3 developers with the effect beyond its threshold and a 95% CI over the 5 seeds
(bootstrap over seeds) excluding 0; otherwise NO-GO and the claim is not made):
- H-dir (non-random mutation): in none/silent worlds (no copying, no communication) S_30 - S_0 >= 0.10. Notes converge
  although nothing is copied or exchanged. Reported with it: S_30 between notes of different seeds of the same model.
- H-dialect (local linguistic drift): at round 30, neighbour minus non-neighbour similarity, none/talk minus none/silent,
  >= 0.03.
- H-trace (genealogy recoverable from text): copy/silent worlds; for each copy event at round t <= 25 where neither
  child nor parent is replaced again by t+5, the child's note at t+5 is matched to the most similar of the 6 parents of
  that selection event (their notes at t+5). Accuracy - 1/6 >= 0.15.
Exploratory only: half-life of initial content words; copy vs none effect on S_t; skip rate by initial note type.
Critique noted in advance: convergence under rewriting can be "the model's default style" - that is the claim (mutation
biased toward model-specific attractors), not a confound; H-trace can be inflated if parents and children happen to be
neighbours, so it is evaluated in silent worlds only.

### P4 outcome (2026-12-14; 5 models x 4 cells x 5 seeds, all 100 runs; <= 1 unparsed decision per run)
Analysis: `analyze_culture.py` (fixed before data); outputs `research/outputs/llm_agents/culture_L/`.
Mean pairwise note similarity S rises from 0.023 at round 0 to 0.10-0.24 at round 30 in every model and cell.
- H-dir GO (3 developers): S_30 - S_0 in none/silent worlds (no copying, no talk): gemma4:e4b +0.131 [0.118, 0.144],
  gpt-oss +0.174 [0.161, 0.187], qwen3.5:9b +0.140 [0.130, 0.148] pass; ministral-3 +0.089 and olmo-3-instruct +0.087
  are positive with CIs excluding 0 but below the 0.10 threshold. Notes converge without copying or communication.
  Similarity between notes of *different* seeds of the same model (0.109-0.199) equals similarity within a seed
  (0.109-0.197): the notes converge to a model-specific attractor, not to a shared local history.
- H-dialect NO-GO: neighbour minus non-neighbour similarity, talk minus silent, +0.003 to +0.029 (none >= 0.03).
  No local dialects within 30 rounds.
- H-trace NO-GO: parent identification from text beats chance (1/6) by -0.07 to +0.12; passes in none. Copied notes
  are rewritten towards the model's attractor within 5 rounds, so genealogy is not recoverable from text.
Reading: self-rewriting in these models is directed mutation towards a model-specific default; heredity of text is
erased quickly. Pilot only; not taken to a confirmatory study.
