# FINDINGS v2 — Robust end-to-end suite

IoT size ceiling is reframed for API-based agents as the joint constraint of context memory, token/request throughput, and daily USD budget. Replication is viable only when capability also clears a floor (intersection condition).

## API / memory ceiling
- Discrete viable pair rate: **0.4**
- Monte Carlo viable rate: **0.331375** (95% CI [0.32105952101159524, 0.3416904789884047])
- Memory fail rate: 0.316875
- Budget fail rate: 0.036
- Capability fail rate: 0.475875

## Coupled ecology contrasts
- `hybrid_vs_above_ceiling`: **0.2885714285714286**
- `hybrid_vs_below_capability`: **0.29714285714285715**
- `wsp_vs_no_mutation`: **0.4057142857142857**
- `markets_only`: **0.9685714285714285**
- `compromise_only`: **0.9857142857142858**
- `hybrid`: **0.8428571428571429**

_Persistence is jointly gated by API/memory/compute ceilings and the capability floor. Either a strong markets path or a strong compromise path can sustain lineages when under-ceiling; raising the ceiling barrier or lowering capability cuts hybrid persistence by ~0.29. WSP-like mutation materially raises persistence vs no mutation; strong eradication cuts it._

## Scenario persistence (mean, 95% bootstrap CI)
- **strong_markets_weak_compromise**: 1.000 [1.000, 1.000]
- **weak_markets_strong_compromise**: 1.000 [1.000, 1.000]
- **compromise_only_under_ceiling**: 0.986 [0.971, 0.997]
- **markets_only_under_ceiling**: 0.969 [0.949, 0.986]
- **hybrid_wsp_mutation**: 0.951 [0.929, 0.971]
- **hybrid_under_ceiling**: 0.843 [0.806, 0.880]
- **hybrid_above_ceiling**: 0.554 [0.503, 0.603]
- **hybrid_below_capability_floor**: 0.546 [0.494, 0.597]
- **hybrid_no_mutation**: 0.546 [0.494, 0.597]
- **hybrid_strong_eradication**: 0.411 [0.360, 0.466]

## Top sensitivity factors
- `earn_mu=2.0` → persist 0.160 (Δ -0.687)
- `compute_cost=12.0` → persist 0.167 (Δ -0.680)
- `eradication_intensity=0.4` → persist 0.373 (Δ -0.473)
- `under_ceiling=0.5` → persist 0.533 (Δ -0.313)
- `capability=0.3` → persist 0.540 (Δ -0.307)
- `base_infect_p=0.01` → persist 0.573 (Δ -0.273)
- `mutate_p=0.0` → persist 0.600 (Δ -0.247)
- `wsp_enabled=1.0` → persist 0.913 (Δ +0.067)

## Strong results
- **Ceiling gate is first-order** — hybrid persist 0.84→0.55 above ceiling; SIS endemic rate 1.0 under ceiling vs 0.0 above (see CLAIMS.md C4–C6)
- **Capability floor binds independently** — below-floor hybrid ~0.55; API MC capability fail ~48% (prior-dependent; CLAIMS.md C2–C3)
- **Either persistence path can suffice if strong** — markets-only ~0.97 and compromise-only ~0.99 under ceiling; hybrid ~0.84 with moderate params (C7; not 'hybrid always wins')
- **WSP-like mutation raises persistence** — wsp_vs_no_mutation ≈ +0.41 in stylized model (C8)
- **Eradication selects stealth / cuts persistence** — strong eradication persist ~0.41; stealth share rises with intensity
- **Law still misfits non-classic cases** — Classic intentional worm (S1) fits CFAA; negligent escape, open-weight evolution, economic persistence, and multi-parent lineages systematically break intent, damage, defendant, and causation elements.