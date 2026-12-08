# Research workspace

- `popwatch/`: the harness and the two simulated worlds (coordination world, benchmark-decay
  world), detectors, the plural report and scaling fits.
- `scripts/`: experiment suites (`run_popwatch.py`), analysis (`analyze_popwatch.py`,
  `analyze_controls.py`), the out-of-sample pre-registration (`preregister_oos.py`), exact
  replay of stored runs (`replay_check.py`), fresh-seed replication
  (`fresh_seed_replication.py`) and the harness demo (`demo_harness.py`).
- `llm_collusion/`: the pre-registered analysis of language-model price-fixing logs.
- `outputs/popwatch/`: figures, tables and the findings brief
  ([`FINDINGS_popwatch.md`](outputs/popwatch/FINDINGS_popwatch.md)); raw runs are gitignored.
- `CLAIMS.md`: every claim with its status and evidence. `DATA_PROVENANCE.md`: data sources.
- `tests/`: harness tests, including bitwise determinism given a seed.

```bash
# from the repository root
python3 -m venv .venv
.venv/bin/pip install -r research/requirements.txt
.venv/bin/python -m pytest research/tests -q
.venv/bin/python research/scripts/run_popwatch.py all        # every suite; hours on 20 cores
.venv/bin/python research/scripts/analyze_popwatch.py
.venv/bin/python research/scripts/analyze_controls.py
bash research/llm_collusion/fetch_data.sh && .venv/bin/python research/llm_collusion/analyze.py
bash paper/build.sh
```
