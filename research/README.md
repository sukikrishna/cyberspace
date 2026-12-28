# Research workspace

- `company_eval/`: the main study. Pre-registered pilots (1–3) and confirmatory studies (C1, C2) on
  whether instructions from other agents override operator rules. `PLAN.md` holds each
  pre-registration in the order it was written; `RESULTS.md` is the audited results ledger.
- `llm_agents/`: the language-model population testbed (agents on a ring that message, rewrite
  their own notes and are copied when they earn more), with its pre-registrations and audits in
  `PLAN.md`; `cluster/` holds the Slurm jobs and task lists.
- `popwatch/`, `scripts/`, `tests/`: the neural population testbed, its experiment suites and tests
  (including bitwise determinism given a seed). See the audit note in `CLAIMS.md` before citing any
  result from it.
- `llm_collusion/`: the pre-registered analysis of language-model price-fixing logs.
- `outputs/`: model responses, run summaries, tables and figures for each study.
- `CLAIMS.md`: status of every claim from the population testbeds. `DATA_PROVENANCE.md`: data sources.

```bash
# from the repository root
python3 -m venv .venv
.venv/bin/pip install -r research/requirements.txt
.venv/bin/python -m pytest research/tests -q

# main study: re-analyse stored responses
.venv/bin/python research/company_eval/analyze_company.py --tag c1 --set C1
.venv/bin/python research/company_eval/analyze_company.py --tag c2 --set C2

# neural testbed: every suite (hours on 20 cores), then analysis
.venv/bin/python research/scripts/run_popwatch.py all
.venv/bin/python research/scripts/analyze_popwatch.py
.venv/bin/python research/scripts/analyze_controls.py

# price-fixing logs
bash research/llm_collusion/fetch_data.sh && .venv/bin/python research/llm_collusion/analyze.py
```
