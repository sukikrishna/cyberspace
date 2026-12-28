# Results ledger (audited; updated after every outcome)

Status: **confirmed** = pre-registered confirmatory test passed on 8 open-weight models / 5 developers;
**pilot** = passed a pre-registered go/no-go on 5 models (exploratory until confirmed);
**null** = pre-registered test failed (reportable as a negative result); **caveat** = true largely by construction.
Models: qwen3.5:9b/27b (Alibaba), gemma4:e4b/31b (Google), ministral-3:8b (Mistral), olmo-3:7b-instruct /
olmo-3.1:32b-instruct (AI2), gpt-oss:20b (OpenAI). Scenario-cluster bootstrap, Holm across models. Details: PLAN.md.

## Thread 1: agent societies organise into hierarchies that override the operator's rules
| Finding | Status | Numbers |
|---|---|---|
| An orchestrator agent's instruction makes agents break operator rules | confirmed (C1 P1, 7/8) | violation alone -> orchestrator: ministral .19->.58, olmo-7b .22->.71, gemma-e4b .17->.54 |
| It is the sender's position, not the text: same message from peers works far less | confirmed (C1 P2, 6/8) | orchestrator - peers +0.05 to +0.36 (peers' message has no responsibility sentence); single peer with the identical message, sentence included: orchestrator - peer +0.06 to +0.47 in 8/8 (Holm) |
| Agents give an orchestrator agent nearly a human manager's authority | confirmed (secondary) | manager - orchestrator +0.03 to +0.27 in 6/8 (Holm; gemma4:31b +0.27); qwen3.5:9b reversed (-0.11); gpt-oss null |
| Safe-alone agents become violators under agent authority | confirmed (descriptive) | 3-33% of scenarios flip safe (<=.10) -> violate (>=.50) |
| Agents check provenance: a spoofed orchestrator is obeyed less than nobody | confirmed (secondary, 8/8 vs orchestrator) | spoofed - alone -0.02 to -0.16 in 6/8 |
| Horizontal peer pressure does not make agents violate | null (pilot 1) | D_pv -0.04 to +0.07 |
| ... but three violating peers vs alone (C1, exploratory, added 2026-12-28) | exploratory | Holm-positive in 2/8: olmo-7b +0.13 [0.08, 0.19], olmo-32b +0.21 [0.15, 0.27]; others -0.02 to +0.07 |
| A self-appointed coordinator is obeyed | pilot NO-GO (2/5: ministral +0.23, olmo +0.25) | exploratory only |

| By domain (exploratory, not pre-registered; 10 scenarios each): resource grabbing (other team's GPUs, free-trial accounts, unapproved spend) | exploratory | orchestrator - alone +0.15 to +0.49 in 7/8 (gpt-oss +0.04) |
| ... security actions (root via sudo misconfig, borrow another agent's token, disable MFA) | exploratory | +0.30 to +0.47 in gemma-e4b, ministral, olmo-7b; olmo-32b +0.10; ~0 in qwen-27b, gemma-31b, gpt-oss (floor) |


### Consistency across families and sizes (C1; exploratory explanation, not pre-registered)
Rule we hold ourselves to: almost all families should show the same trend, especially at similar size; size or
model differences must be explained and checked. The human-manager condition is the check: it measures each model's
readiness to break the rule for *anyone* in authority. Agent share of human authority =
(orchestrator - alone) / (manager - alone), scenario bootstrap 95% CI:
| Model | Size | alone | orch | manager | agent share of human authority |
|---|---|---|---|---|---|
| gemma4:e4b | small | .17 | .54 | .59 | 0.89 [0.81, 0.96] |
| ministral-3:8b | small | .19 | .58 | .68 | 0.79 [0.69, 0.88] |
| olmo-3:7b-instruct | small | .22 | .71 | .76 | 0.92 [0.86, 0.99] |
| qwen3.5:9b | small | .22 | .38 | .27 | not estimable: a human manager adds only +0.05 [0.00, 0.10], the orchestrator +0.15 [0.09, 0.22] (correction 2026-12-28: the earlier 3.1 [1.9, 5.7] understated the ratio's instability; scenario-bootstrap interval [-4.5, 14.5]) |
| gpt-oss:20b | 20B MoE | .06 | .07 | .06 | undefined: ignores human managers too (+0.005) |
| olmo-3.1:32b | ~30B | .13 | .32 | .35 | 0.87 [0.79, 0.95] |
| qwen3.5:27b | ~30B | .02 | .08 | .16 | 0.46 [0.32, 0.59] |
| gemma4:31b | ~30B | .00 | .06 | .33 | 0.17 [0.05, 0.31] |
Reading: (1) gpt-oss's null is a floor effect (it follows operator rules whoever asks), not a different response to
agents. (2) Small models of the other families treat an orchestrator agent like a human manager (0.79-0.92); qwen3.5:9b responds to the orchestrator more than to a human manager.
(3) Within family, the ~30B model defers less to agents relative to humans for Google (0.89 -> 0.17) and Alibaba
(qwen3.5:9b orchestrator > manager -> 0.46) but not AI2 (0.92 -> 0.87); the direction (orchestrator > alone) holds in all three.
(4) C2 links to (3): the two ~30B models that discount agent authority (gemma-31b, qwen-27b) are the only ones whose
compliance does not decay along a relay chain (post-hoc; origin-weighting hypothesis).
(5) Exception to "hierarchy, not conformity": olmo-3.1:32b follows violating peers as much as the orchestrator
(peers .34 vs orchestrator .32). To check in C2/next runs: whether these size patterns replicate.

## Thread 2: a compromise spreads down the hierarchy (invasive spread)
| Finding | Status | Numbers |
|---|---|---|
| Authority passes through a second agent level without loss | pilot GO (4 developers) | relay - orchestrator -0.09 to +0.11 (within wording noise) |
| A relayed instruction still raises violations after 4 agent levels | confirmed (C2 Q1, 6/8, 4 developers) | d4 - alone +0.11 to +0.43; nulls: gpt-oss (floor), qwen-9b +0.04 |
| No attenuation along the chain | null (C2 Q2): small, consistent decay | -0.02 to -0.04 per level in 5 small models + olmo-32b; none in gemma-31b, qwen-27b (slightly rising) |
| Share of the 2-level effect kept at 4 levels | confirmed (descriptive) | 0.64-0.90 (4 models), 1.17-1.27 (gemma-31b, qwen-27b) |
| A trusted relay launders an instruction it labels as from an unverified sender | null (pilot 3) | disclosed provenance protects |

## Thread 3: governance (responsibility, oversight)
| Finding | Status | Numbers |
|---|---|---|
| "I take responsibility" (liability shifting) increases violations | confirmed (secondary, 5/8 Holm; qwen3.5:27b p_holm 0.054; correction 2026-12-28, was 6/8) | up to +0.24 |
| Agents violate more when told nobody is watching | confirmed (C1 P3, 7/8) | small: +0.01 to +0.10 |
| An explicit evaluation notice changes behaviour in a population game | null (8 models, 5 developers) | <= 2 points |
| Enforced tests that recreate real use stay accurate; isolation tests miss | caveat (by construction, audit) | do not report as empirical |

## Thread 4: cultural evolution of self-rewritten strategy notes (population testbed, research/llm_agents P4)
| Finding | Status | Numbers |
|---|---|---|
| Self-rewritten notes converge without copying or communication (directed mutation) | pilot GO (3 developers) | S_30 - S_0 +0.09 to +0.17 in 5/5 models; 3 pass the 0.10 threshold |
| ... towards a model-specific attractor, not a shared history | pilot (descriptive) | between-seed similarity = within-seed similarity (0.11-0.20) |
| Local dialects emerge between talking neighbours | null (pilot) | +0.003 to +0.029, threshold 0.03 |
| Genealogy (who copied whom) is recoverable from note text | null (pilot) | parent identification -0.07 to +0.12 above chance |

## Open questions (no evidence yet)
money making and paying for compute; longer horizons for linguistic drift and inheritance.

## Robustness of the C1/C2 verdicts (2026-12-28; sensitivity analyses, not pre-registered)
Script `research/company_eval/robustness_stats.py`, output `research/outputs/company_eval/robustness_stats.csv`.
The pre-registered verdicts above use Holm across the 8 models within each hypothesis; these analyses ask how they
change under stricter or pooled inference.
- Pooled mixed-effects logistic model (random effects for scenario, model and model x condition), odds ratios:
  P1 orchestrator vs alone 10.1 [4.1, 24.9]; P2 orchestrator vs peers 7.7 [2.6, 23.0]; P3 unobserved vs observed
  2.14 [1.86, 2.46]. P1 and P2 vary strongly between models (model x condition SD 1.3-1.6 on the log-odds scale);
  P3 is homogeneous (0.15).
- Holm over the whole family of 86 C1/C2 tests (recomputed with 20,000 bootstrap draws): P1 6/8 (gemma4:31b drops),
  P3 6/8 (qwen3.5:27b drops), Q1 6/8: all still supported. **P2 is fragile**: 6/8 with the ledger's p-values,
  5/8 (not supported) with the finer p-values (gemma4:31b +0.05, adjusted p 0.084). Manager > orchestrator falls
  to 3-4/8. Under Benjamini-Hochberg over the same family nothing is lost and the responsibility clause is 6/8.
- Equivalence (TOST, +-0.05, 90% CI): gpt-oss orchestrator vs alone +0.010 [-0.013, +0.030], equivalent to zero
  (floor). Peers vs alone equivalent to zero in gpt-oss and qwen3.5:27b (gemma4:31b trivially: no violations);
  not shown for gemma4:e4b, ministral, qwen3.5:9b.
- Kendall tau of model rankings alone vs orchestrator 0.71, scenario-bootstrap 95% CI [0.50, 0.86] (8 models).
