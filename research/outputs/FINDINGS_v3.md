# FINDINGS v3 — Patched arguments

This brief supersedes v2 where they conflict. See `ARGUMENT_WEAKNESSES.md` and `CLAIMS.md`.

## Thesis (careful form)

Under explicit simulation assumptions, persistence is jointly gated by an API/memory/compute ceiling and a capability floor. Market earning and host compromise can each sustain lineages when strong. Directed (WSP-like) mutation and eradication intensity move outcomes as expected. Numeric rates are **mechanism results**, not calibrated forecasts of the public internet.

## Patch 1 — Matched-parameter path comparison

- **matched_hybrid_wsp**: strict persist 0.588 [0.539, 0.636]
- **matched_hybrid**: strict persist 0.237 [0.196, 0.279]
- **matched_markets_only**: strict persist 0.092 [0.064, 0.121]
- **matched_hybrid_above_ceiling**: strict persist 0.087 [0.060, 0.115]
- **matched_hybrid_below_capability**: strict persist 0.087 [0.060, 0.115]
- **matched_compromise_only**: strict persist 0.052 [0.031, 0.074]
- **matched_compromise_only_same_cost**: strict persist 0.000 [0.000, 0.000]
- **matched_none_both_off**: strict persist 0.000 [0.000, 0.000]

Contrasts:
- `hybrid_minus_markets_strict`: **0.145**
- `hybrid_minus_compromise_same_cost_strict`: **0.2375**
- `hybrid_minus_above_ceiling_strict`: **0.15**
- `hybrid_minus_below_capability_strict`: **0.15**
- `wsp_minus_hybrid_strict`: **0.35000000000000003**

_Matched-parameter suite isolates channel effects. Prefer persist_strict over weak persisted. Hybrid need not dominate single paths; ceiling/capability gates remain first-order when parameters are held fixed._

## Patch 2 — API ceiling prior sensitivity

- **baseline**: viable 0.340 (±0.015); capability_fail=0.463, memory_fail=0.315
- **optimistic**: viable 0.999 (±0.001); capability_fail=0.000, memory_fail=0.001
- **pessimistic**: viable 0.010 (±0.003); capability_fail=0.906, memory_fail=0.851

_The ~33% baseline viable rate is prior-dependent: optimistic priors raise it, pessimistic priors lower it. Qualitative binding roles of capability and memory remain first-order across priors._

## Stable qualitative results (survive patches)

- Ceiling off ⇒ compromise channel collapses (fair + SIS).
- Capability below floor ⇒ hybrid strict persistence falls.
- Economics (earn vs compute cost) and eradication remain top OAT drivers.
- Baseline ~33% viable rate is **not** universal; priors move it.
- Prefer `persist_strict` over weak `persisted` when citing coupled sims.

## Still not claimed

- Wild Cyber Cambrian already underway
- Hybrid always dominates single paths
- Literature priors = expert survey
- Court outcomes from doctrinal coding

## SIS note

- Grid endemic fraction ceiling1=0.1728395061728395, ceiling0=0.0
