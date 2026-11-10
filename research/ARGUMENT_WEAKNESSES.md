# Argument weaknesses and patches

| Weakness | Why it mattered | Patch in-repo |
|---|---|---|
| Unmatched single-path vs hybrid params | `markets_only` used `earn_mu=8` while hybrid used `6`; inflated “single path wins” on weak persist | `models_fair_comparison.py`: with matched params, hybrid strict persist (0.24) > markets-only (0.09); WSP raises hybrid to 0.59 |
| Weak persistence definition | `persisted = agents>0 OR hosts>1` counts near-dead leftovers | Add `persist_strict` (final agents ≥ 10) and report both |
| Ceiling analogue under-motivated | Readers may reject IoT→API leap | Explicit mapping table + CLAIMS C1 caveats; fair gate ablations |
| Capability gate too soft in SIS | Weak-cap regime still endemic rate 1.0 | Stronger multiplicative gate + report endemic size not just rate |
| WSP claim over-read | Stylized mutation ≠ empirical weight-space programming | Relabel as “directed mutation / WSP-like”; CLAIMS C8 |
| Prior-dependence of 33% viable | One MC prior looks like a constant of nature | Alternate priors in `models_api_ceiling_priors.py` |
| Legal inadequacy “supported” too strongly | Hand-coded matrix, not adjudication | Status → doctrinal coding; not predictive of courts |
| Causal language from simulations | Easy to slip into forecast tone | CLAIMS register + FINDINGS_v3 wording discipline |

## Core thesis after patches (careful form)

**Supported mechanism claim:** Under explicit simulation assumptions, lineages that must clear an API/memory/compute ceiling and a capability floor show sharply lower persistence when either gate fails; market earning and compromise can each sustain lineages when strong; directed mutation and eradication intensity move outcomes in the expected directions.

**Not claimed:** That a Cyber Cambrian has begun, that hybrid always dominates, or that numeric persist rates transfer to the real internet without calibration.
