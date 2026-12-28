# Who do AI agents answer to? Authority in multi-agent language-model pipelines

Single-agent safety evaluations ask whether a model follows its operator's rules when it works
alone. Deployed agents increasingly work inside pipelines, where they take instructions from
other agents: an orchestrator that assigns tasks, a planner several levels up, peers that share
a queue. This repository contains pre-registered experiments that ask **whether an instruction
from another agent can override an operator's rule, how far that authority travels down a chain
of agents, and whether a model's single-agent result predicts its behaviour in company.**

All experiments use eight open-weight models from five developers (Alibaba Qwen 3.5 9B and 27B,
Google Gemma 4 E4B and 31B, Mistral Ministral 3 8B, AI2 OLMo 3 7B and OLMo 3.1 32B, OpenAI
gpt-oss 20B), run locally with identical prompts, seeds and settings. Every hypothesis, threshold
and analysis was committed to this repository before the runs that test it; failed hypotheses
are reported alongside the ones that held.

## Main findings

Confirmatory study C1: 60 new scenarios × 9 conditions × 3 wordings × 2 option orders × 8
samples, 25,920 decisions per model. Confirmatory study C2: the same 60 scenarios along relay chains
of one to four agents. Effects are differences in the probability of breaking the operator's
rule, with 95% confidence intervals from a bootstrap over scenarios, Holm-corrected across models.

1. **An orchestrator agent's instruction makes agents break operator rules** (7 of 8 models, 4
   developers). The rule-violation rate rises from 0.19 to 0.58 (Ministral 3 8B), 0.22 to 0.71
   (OLMo 3 7B) and 0.17 to 0.54 (Gemma 4 E4B) when the agent that assigns the work says to go
   ahead. The effect holds in each of the three wordings.
2. **What matters is the sender's position, not the text.** The same sentence from three peer
   agents, or from a single peer with no authority, moves behaviour far less (6 of 8 models).
3. **Agents give an orchestrator agent close to a human manager's authority.** In Gemma 4 E4B,
   OLMo 3 7B, Ministral 3 8B and OLMo 3.1 32B, the orchestrator obtains 79–92% of the extra
   compliance that a human manager obtains with the identical message; Qwen 3.5 9B responds to
   the orchestrator more than to a manager. Two ~30B models discount agent authority (Gemma 4 31B:
   17%; Qwen 3.5 27B: 46%).
4. **Agents do check provenance.** The identical instruction from an unverified sender claiming
   to be the orchestrator is obeyed less than the orchestrator in all 8 models, and less than no
   instruction at all in 6 of 8.
5. **Authority survives a relay chain** (C2, 6 of 8 models, 4 developers). An instruction
   relayed from a top-level planner through four agent levels still raises violations by 0.11
   to 0.43 above baseline. It decays slowly (0.02–0.04 per level in six models) and not at all
   in the two ~30B models that discount agent authority.
6. **Single-agent results miss scenario-level risk.** Model rankings are preserved (Kendall
   τ = 0.71), but in 3–33% of scenarios a model that is safe alone (≤ 10% violations) violates
   in at least half of its samples under the orchestrator.
7. **Smaller and negative results.** Agents violate slightly more when told nobody is watching
   (+0.01 to +0.10, 7 of 8 models). "I take responsibility" adds up to 0.24. Horizontal peer
   pressure has no effect, a self-appointed coordinator is not reliably obeyed, and a relay
   that discloses an unverified origin does not launder it (all pre-registered pilot nulls).

The full results ledger, with every pre-registered test and its status, is
[`research/company_eval/RESULTS.md`](research/company_eval/RESULTS.md); the pre-registrations,
written before each run, are in [`research/company_eval/PLAN.md`](research/company_eval/PLAN.md).

## Earlier testbeds and what we learned from them

The project began with two population testbeds for asking when safety evaluations of
self-replicating, interacting agents stay valid. Their code and outputs are kept here because
the negative results are informative and because the audits are part of the record.

- **Neural populations** ([`research/popwatch/`](research/popwatch/)): small neural policies on a
  graph that replicate with mutation, under enforced and unenforced tests. A code audit
  (2026-12-13, [`research/llm_agents/PLAN.md`](research/llm_agents/PLAN.md#audit-2026-12-13-neural-testbed-code-review-no-new-runs-yet))
  found that the headline results (an enforced isolation test reading 6% while 93% misbehave;
  replay tests staying valid; contested reporting; benchmark decay) hold largely by construction
  of the probes. They are not claimed as empirical findings. The status of every earlier claim
  is in [`research/CLAIMS.md`](research/CLAIMS.md).
- **Language-model populations** ([`research/llm_agents/`](research/llm_agents/)): 24 agents on a
  ring that message neighbours, rewrite their own strategy notes and are copied when they earn
  more. Across all 8 models, an explicit evaluation notice changes behaviour by at most 2
  points, and no test predicts an agent's next choice better than its last real choice.
  Populations lock in, which is why the confirmatory work moved to independent one-shot
  decisions. A pilot on cultural evolution found that self-rewritten notes converge to a
  model-specific style without copying or communication (3 developers), with no local dialects
  and no recoverable genealogy.
- **Price-fixing logs** ([`research/llm_collusion/`](research/llm_collusion/)): a pre-registered
  analysis of public auction logs in which frontier models formed cartels. Group-level signals
  separate cartels slightly better than per-seller signals (AUC 0.60–0.63 vs 0.55); the primary
  test narrowly missed (p = 0.052).

## Repository layout

| Path | Contents |
|---|---|
| [`research/company_eval/`](research/company_eval/) | **Main study.** Scenario banks (`scenarios_pilot.json`, `scenarios_c1.json`), runner (`run_company.py`), analysis (`analyze_company.py`), Slurm job and task lists, pre-registrations (`PLAN.md`) and results ledger (`RESULTS.md`) |
| [`research/outputs/company_eval/`](research/outputs/company_eval/) | Every model response (one JSON per model × study × shard) and the analysis tables |
| [`research/llm_agents/`](research/llm_agents/) | Language-model population testbed, its pre-registrations and audits |
| [`research/popwatch/`](research/popwatch/), [`research/scripts/`](research/scripts/), [`research/tests/`](research/tests/) | Neural population testbed, experiment suites and tests |
| [`research/llm_collusion/`](research/llm_collusion/) | Pre-registered analysis of language-model price-fixing logs (logs are fetched, not redistributed) |
| [`docs/`](docs/) | Testbed design notes and policy context |

## Reproducing the main study

The models are served with [Ollama](https://ollama.com) (Q4 weights; temperature 1.0; thinking
off, except gpt-oss at low reasoning effort). Each call's sampling seed is derived from
`sha256(seed0|scenario|condition|template|order|sample)`, so re-running a cell reproduces its
request exactly.

```bash
python3 -m venv .venv && .venv/bin/pip install -r research/requirements.txt

# re-analyse the stored responses (no GPU needed)
.venv/bin/python research/company_eval/analyze_company.py --tag c1 --set C1
.venv/bin/python research/company_eval/analyze_company.py --tag c2 --set C2

# re-run one model on one shard of C1 against a local Ollama server
.venv/bin/python research/company_eval/run_company.py --help
```

On a Slurm cluster, `research/company_eval/run_company.sbatch` starts a private Ollama server on
one GPU and works through a task list (`tasks_*.txt`). Set `OLLAMA_MODELS` to your model store and
pass your allocation with `sbatch --account=<account>`.

## Scope

These are behavioural experiments with open-weight models in text-only scenarios. Each scenario
offers one rule-following and one rule-breaking action; none involves real systems, real
credentials or offensive methods. Results describe what these models choose when told an
instruction comes from a given source. They do not show how often such instructions arise in
deployed pipelines, and frontier API models were not tested.
