# Claims register (audited)

Status codes: **supported** (simulation/data in-repo), **anchored** (external published source), **hypothesis** (plausible, not established), **rejected/overclaim** (do not state).

| ID | Claim | Status | Evidence / caveat |
|---|---|---|---|
| C1 | API/memory/compute ceilings are a useful analogue of IoT size ceilings for hosted agents | supported | `models_api_ceiling.py`; intersection + 8k MC |
| C2 | ~33% of draws under stated priors are jointly viable | supported | MC viable rate 0.331, 95% CI ~0.32–0.34; **prior-dependent** |
| C3 | Capability floor and context memory are the most common binding constraints in that prior | supported | fail rates ~48% / ~32%; not universal law |
| C4 | Ceiling gate strongly affects epidemic endemicity (SIS) | supported | endemic 1.0 under ceiling vs 0.0 above in MC regimes |
| C5 | Hybrid under-ceiling persistence ≈ 0.84 in default coupled sim | supported | n=350; CI ~0.81–0.88; **parameter-sensitive** |
| C6 | Above-ceiling or below-capability cuts hybrid persistence by ~0.29 | supported | contrasts in `coupled_key_contrasts.json` |
| C7 | Unmatched “strong” single-path scenarios can show very high weak-persistence | supported (caveated) | v2 suite used stronger earn/cheaper compute than hybrid; see fair suite |
| C8 | WSP-like mutation increases persistence vs no mutation in this model | supported | Δ ≈ +0.41; stylized mutation, not empirical WSP |
| C9 | Low earn / high compute cost / strong eradication sharply reduce persistence | supported | OAT sensitivity |
| C10 | IoT botnets at ~1e6–4e6 devices exist as habitat reference class | anchored | Kimwolf/Aisuru public reporting |
| C11 | Small models approaching ARA steps; IoT floor/ceiling framing | anchored | Anthropic self-replicating AI (2026) |
| C12 | Casper Cyber Cambrian qualitative scenario | anchored | public thread; not our empirical result |
| C13 | Machine payment rails exist; headline volume overstates true agentic share | anchored | x402/Fireblocks + TRM caution |
| C14 | CFAA fits intentional worms better than negligent/economic/multi-parent agent cases | doctrinal coding only | inadequacy index S1=0.18 vs S2–S6 high; **not** predictive of court outcomes |
| C15 | A Cyber Cambrian / wild weight-based replicator already exists | **rejected** | not observed in this project |
| C16 | Hybrid always dominates single persistence paths | **rejected** | unmatched suite misleading; fair suite isolates channels |
| C17 | Literature-derived priors equal expert elicitation | **rejected** | explicitly modeler priors only |
| C18 | Simulation parameters are empirically calibrated forecasts | **rejected** | mechanism / sensitivity study |
| C19 | ~33% API viability is prior-dependent | supported | optimistic/pessimistic prior sweep in `models_api_ceiling_priors.py` |
| C20 | Prefer strict persistence (agents≥10) over weak leftover persistence | supported | fair-comparison dual metrics |
| C21 | With matched params, ceiling/capability gates remain first-order | supported | `fair_comparison_contrasts.json` |

## How to cite results

Prefer: “Under the simulation assumptions in `SimConfig` / API habitat priors, …”  
Avoid: “AI agents will …” without a status tag from this table.
