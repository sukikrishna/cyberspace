# Policy context: these laws assume measurement works

California's frontier-AI framework is built on a chain of *measurements*: developers
write frameworks, test against them, and report incidents, and licensed third parties
verify those claims. Every link assumes an evaluation tells the truth about the system
it evaluates. PopWatch tests that assumption in the setting where it is weakest:
populations of agents that replicate, modify themselves, and coordinate, and that are
selected (by markets, by operators, or by their own self-modification) against the
evaluations applied to them.

> Status note. Statutory descriptions below paraphrase public summaries. Check the
> exact language against the enacted text on leginfo.ca.gov and the GovOps report
> before quoting. This is not legal advice.

## Hooks

| Instrument | What it relies on | What PopWatch measures for it |
|---|---|---|
| **SB 53, Transparency in Frontier AI Act** (signed Sept 29, 2025; in force Jan 1, 2026) | Published frontier-AI frameworks; reporting of *critical safety incidents* to Cal OES. One incident category covers a model using **deceptive techniques against its developer to subvert controls or monitoring**. | Whether monitoring can see that kind of subversion at all. In E1, agents that pass the static isolation eval while defecting in deployment are the population-level form of "subverting monitoring". The eval–reality gap measures how much an incident pipeline built on static evals would miss. |
| **SB 813 and AB 1405** (signed Sept 2026, per the Governor's office) | *Independent verification organizations* (IVOs) that assess AI systems, plus a state registry and independence standards for AI auditors. | What an IVO needs to run: an open, plural probe suite (static, clone-sandbox, context-replay, telemetry, early-warning), calibrated to a stated false-alarm rate, that reports disagreement rather than a single pass/fail. |
| **Executive Order N-9-26** (Sept 2026) and the **GovOps report "AI Safety in 2026 and Beyond"** (Nov 2026) | Recommends licensed independent evaluators, emergency-shutdown authority, expanded incident reporting, a **standby cap on recursive self-improvement** (an AI designing its own successor without human input), and reporting of the share of AI R&D that is automated. | An RSI cap is only as good as the measurement that triggers it. E1/E2 give the first scaling laws for how fast self-modification erodes evaluation validity (eval half-life vs. population size and self-modification compute K), and for how much lead time population-level probes buy before a collective behaviour becomes visible. |
| **EU AI Act** (GPAI models with systemic risk) | Model evaluation and adversarial testing obligations for providers. | The same question in a different regime: does a fixed evaluation protocol stay valid when the evaluated population adapts? |

## The argument in one paragraph

These instruments put a lot of weight on *knowing*: knowing whether a model is safe,
whether an incident happened, whether self-improvement has crossed a line. Control
measures such as shutdown authority and an RSI cap come after that knowledge and are
only as good as it is. PopWatch's preliminary results show that once a population can
adapt to its evaluator, a single static evaluation does not just become noisy. It
becomes **confidently wrong**: it reports safety while hidden collective misbehaviour
rises (E1), and the same thing happens with real neural networks on real data (E2).
The fix we propose is epistemic, not coercive. Use several independent probes that
make different assumptions, refresh them on a measured schedule, calibrate them
against known-benign populations, and send their disagreements to human judgment.

## Related technical anchors

- Anthropic Frontier Red Team, self-replication evaluations of small models (2026):
  <https://www.anthropic.com/research/self-replicating-ai>
- GovAI, *Assessing the Risk of AI-Enabled Computer Worms* (2026):
  <https://cdn.governance.ai/Report_Assessing_the_Risk_of_AI_Enabled_Computer_Worms.pdf>
- Takehi, Teoh, Zhang & Khattab, *Sparks of Weight-Space Programming* (blog report,
  2026): LLMs editing network weights directly without gradients. Follow-ups:
  arXiv 2611.09382, 2611.21449, 2611.26841. Our "directed best-of-K self-modification"
  is a stylised stand-in for this capability, not an implementation of it.
- Casper (2026), the "Cyber Cambrian" thread. This motivates the population framing
  (earlier context work is kept under the git tag `archive/pre-thesis-cleanup`).
