# Cyber Cambrian research project

End-to-end analysis of invasive AI-agent ecology preconditions, models, and legal gaps.

## Run

```bash
cd /Users/sukanya.krishna/Downloads/cyberspace
python3 -m venv .venv
.venv/bin/pip install --index-url https://pypi.org/simple -r research/requirements.txt
# full robust suite (API ceiling + coupled MC + SIS + sensitivity)
MPLBACKEND=Agg .venv/bin/python research/scripts/run_robust_suite.py
# earlier indicator pipeline
MPLBACKEND=Agg .venv/bin/python research/scripts/run_all.py
```

## Outputs

- `outputs/FINDINGS_v3.md` — **primary** patched findings (fair comparison + prior sensitivity)
- `outputs/FINDINGS_v2.md` — earlier robust-suite brief
- `ARGUMENT_WEAKNESSES.md` — known argument gaps and patches
- `CLAIMS.md` — audited claim register (supported / anchored / rejected)
- `DATA_PROVENANCE.md` — dataset sources and regeneration notes
- `outputs/figures/` — plots (api_ceiling_*, coupled_*, sir_*)
- `outputs/tables/` — CSV/JSON including Monte Carlo + CIs
- `elicitation/instrument.json` — expert survey instrument (not yet fielded)
- `tests/` — unit tests for ceiling and epidemic helpers

```bash
.venv/bin/python -m pytest research/tests -q
```

## Workstreams

1. **API/memory/compute ceiling** — IoT-size-ceiling analogue for API agents
2. **Coupled ecology MC** — compromise + markets + stealth + WSP mutation (n=350/scenario)
3. **SIS epidemic** — heterogeneous contacts with ceiling gate
4. **Sensitivity OAT** — earn, cost, eradication, ceiling, capability, mutation
5. **Indicators / legal / elicitation** — from earlier pipeline

