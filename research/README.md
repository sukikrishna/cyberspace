# Research workspace

Two layers live here:

1. **PopWatch** (`popwatch/`, primary): a population-level evaluation harness and two
   reference environments (E1 collective emergence, E2 eval Goodharting). Brief:
   [`outputs/popwatch/FINDINGS_popwatch.md`](outputs/popwatch/FINDINGS_popwatch.md).
2. **Cyber Cambrian ecology** (`src/`, motivation and context): invasive-agent ecology
   preconditions, API/memory ceilings, epidemic and coupled models, legal-gap coding.
   Brief: [`outputs/FINDINGS_v3.md`](outputs/FINDINGS_v3.md).

## Run PopWatch

```bash
# from the repository root
python3 -m venv .venv
.venv/bin/pip install -r research/requirements.txt
.venv/bin/python research/scripts/run_popwatch.py all        # ~3,200 seeded runs; ~2 h on 20 cores
.venv/bin/python research/scripts/analyze_popwatch.py        # tables, figures, findings JSON
.venv/bin/python research/scripts/demo_harness.py            # plural-report demo
.venv/bin/python research/scripts/run_popwatch.py e1 --quick # smoke test
```

## Run the Cyber Cambrian suite

```bash
# from the repository root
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
- `tests/` — unit tests for ceiling/epidemic helpers and the PopWatch harness

```bash
.venv/bin/python -m pytest research/tests -q
```

## Workstreams

0. **PopWatch** — plural probes, null calibration, scaling laws for eval validity (primary)
1. **API/memory/compute ceiling** — IoT-size-ceiling analogue for API agents
2. **Coupled ecology MC** — compromise + markets + stealth + WSP mutation (n=350/scenario)
3. **SIS epidemic** — heterogeneous contacts with ceiling gate
4. **Sensitivity OAT** — earn, cost, eradication, ceiling, capability, mutation
5. **Indicators / legal / elicitation** — from earlier pipeline

