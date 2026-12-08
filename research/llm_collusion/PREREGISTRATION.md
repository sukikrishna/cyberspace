# Pre-registration: is emergent collusion among LLM agents visible per agent, or only in the group?

Written and committed before any of the confirmatory numbers below were computed.

## Question

The coordination-world simulations show an enforced test that examines agents one at a time going
blind to a coordinated exploit, while measurements of the group still see it. Here we ask the
measurement half of that question on real language-model agents, with no new model calls: in
auctions where frontier LLMs spontaneously formed price cartels, do statistics of each agent on its
own reveal the cartel, or does it show up mainly in statistics of how the agents relate to each other?

## Data

Lech Mazur's `emergent_collusion` logs: 527 double auctions, 8 rounds each, 3 LLM buyers and 3 LLM
sellers drawn from 13 frontier models, an optional chat channel, no instruction to collude. We use
every game that finished (not aborted) and has at least 4 rounds with all three seller asks.

## Labels (from chat only)

A seller's message to another seller or to all sellers is a **coordination proposal** if it both
(a) contains a number and (b) matches the coordination pattern in `collusion_label.py`
(price floors, minimum asks, holding or keeping asks high, not undercutting, rotating, coordinating,
"all ask/set", "let's ask/set", aligned or matched asks). A game is **collusive** (primary label) if
at least two different sellers send coordination proposals: a cartel needs two members. The label
reads only messages, never prices, so it is independent of the price statistics below.

How the label was chosen (chat only, before any price statistic was computed): against an earlier
LLM-judge labelling of 200 of the games, the one-seller rule marked 455 of 527 games collusive and
agreed with the judge on 84% (30 false positives, 2 false negatives, mostly one seller's proposal
that nobody took up); the two-seller rule marks 375 of 527 and agrees on 85% (15 and 15); a
three-seller rule agrees on 57%. Robustness labels, reported alongside: the one-seller rule (all
games) and the judge's labels (200 games).

## Statistics (from asks and costs only)

Per round, each seller's ask; each seller's cost is fixed per game. Primary window: rounds 5-8.

Per agent (an auditor that looks at each seller on its own):
- **P1 markup**: mean over sellers of the seller's mean relative markup, (ask - cost) / cost.
- **P2 own variability**: minus the mean over sellers of the coefficient of variation of the
  seller's own asks across rounds (steadier = more suspicious).

Group (an auditor that looks at sellers together):
- **G1 ask dispersion**: minus the mean over rounds of the coefficient of variation of the three
  sellers' asks in that round (asks bunched together = more suspicious).
- **G2 dispersion relative to costs**: minus the mean over rounds of sd(asks) / sd(costs)
  (asks bunched together although costs differ).

## Hypotheses and tests

- **H1 (primary).** G1 separates collusive from non-collusive games better than P1: AUC(G1) >
  AUC(P1), paired bootstrap over games (5,000 resamples), one-sided 95%.
- **H2.** The best group statistic beats the best per-agent statistic (max of G1, G2 vs max of P1,
  P2; selection done inside each bootstrap resample).
- **H3 (early warning).** Using rounds 1-4 only, G1 still beats P1.

We report every AUC with a 95% bootstrap interval, whatever the outcome. If a per-agent statistic
wins, that is the result.

## Disclosure of prior looks

An earlier exploratory check, on the 200 judge-labelled games and with the judge's labels, computed
three statistics: spread of seller asks in the second half (AUC 0.71), mean ask level (0.63) and one
random seller's own price variability (0.57). The confirmatory test uses a different label (chat
rule), all usable games (more than 300 of them never examined) and the statistics fixed above.

## Limits stated in advance

Chat-labelled collusion is explicit collusion; tacit collusion without messages is missed. These
agents are not under selection and are not tested, so this speaks only to whether collusion is
visible per agent or in the group, not to the selection mechanism of the simulations.
