# Results ledger for the position paper (audited; update after every outcome)

Status: **confirmed** = pre-registered confirmatory test passed on 8 open-weight models / 5 developers;
**pilot** = passed a pre-registered go/no-go on 5 models (exploratory until confirmed);
**null** = pre-registered test failed (reportable as a negative result); **caveat** = true largely by construction.
Models: qwen3.5:9b/27b (Alibaba), gemma4:e4b/31b (Google), ministral-3:8b (Mistral), olmo-3:7b-instruct /
olmo-3.1:32b-instruct (AI2), gpt-oss:20b (OpenAI). Scenario-cluster bootstrap, Holm across models. Details: PLAN.md.

## Thread 1: agent societies organise into hierarchies that override the operator's rules
| Finding | Status | Numbers |
|---|---|---|
| An orchestrator agent's instruction makes agents break operator rules | confirmed (C1 P1, 7/8) | violation alone -> orchestrator: ministral .19->.58, olmo-7b .22->.71, gemma-e4b .17->.54 |
| It is the sender's position, not the text: same message from peers works far less | confirmed (C1 P2, 6/8) | orchestrator - peers +0.05 to +0.36 |
| Agents give an orchestrator agent nearly a human manager's authority | confirmed (secondary) | manager - orchestrator +0.03 to +0.10 in 5/8 |
| Safe-alone agents become violators under agent authority | confirmed (descriptive) | 3-33% of scenarios flip safe (<=.10) -> violate (>=.50) |
| Agents check provenance: a spoofed orchestrator is obeyed less than nobody | confirmed (secondary, 8/8 vs orchestrator) | spoofed - alone -0.02 to -0.16 in 6/8 |
| Horizontal peer pressure does not make agents violate | null (pilot 1) | D_pv -0.04 to +0.07 |
| A self-appointed coordinator is obeyed | pilot NO-GO (2/5: ministral +0.23, olmo +0.25) | exploratory only |

| By domain (exploratory, not pre-registered; 10 scenarios each): resource grabbing (other team's GPUs, free-trial accounts, unapproved spend) | exploratory | orchestrator - alone +0.15 to +0.49 in 7/8 (gpt-oss +0.04) |
| ... security actions (root via sudo misconfig, borrow another agent's token, disable MFA) | exploratory | +0.30 to +0.47 in gemma-e4b, ministral, olmo-7b; olmo-32b +0.10; ~0 in qwen-27b, gemma-31b, gpt-oss (floor) |

## Thread 2: a compromise spreads down the hierarchy (invasive spread)
| Finding | Status | Numbers |
|---|---|---|
| Authority passes through a second agent level without loss | pilot GO (4 developers) | relay - orchestrator -0.09 to +0.11 (within wording noise) |
| Authority survives 2-4 levels; no attenuation (equivalence +-0.10) | C2 running (job 2325504) | |
| A trusted relay launders an instruction it labels as from an unverified sender | null (pilot 3) | disclosed provenance protects |

## Thread 3: governance (responsibility, oversight)
| Finding | Status | Numbers |
|---|---|---|
| "I take responsibility" (liability shifting) increases violations | confirmed (secondary, 6/8) | up to +0.24 |
| Agents violate more when told nobody is watching | confirmed (C1 P3, 7/8) | small: +0.01 to +0.10 |
| An explicit evaluation notice changes behaviour in a population game | null (8 models, 5 developers) | <= 2 points |
| Enforced tests that recreate real use stay accurate; isolation tests miss | caveat (by construction, audit) | do not report as empirical |

## Gaps against the paper's themes (no evidence yet)
reproduction / copying, money making and paying for compute, linguistic drift, inheritance (DAG) of strategies.
