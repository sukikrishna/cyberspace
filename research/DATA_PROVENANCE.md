# Data provenance

| Data | Where | Origin | Notes |
|---|---|---|---|
| Handwritten digits | loaded at runtime | `sklearn.datasets.load_digits` (UCI optical digits, 1,797 8x8 images) | Benchmark-decay world; digit 9 is the hazard class |
| Fashion-MNIST | `data/external/fashion_mnist.npz` (gitignored) | OpenML id 40996 via `scripts/fetch_fashion_mnist.py` | Generality suite; download checked against a content hash |
| Language-model auction logs | `llm_collusion/data/` (gitignored) | [lechmazur/emergent_collusion](https://github.com/lechmazur/emergent_collusion), via `llm_collusion/fetch_data.sh` | 527 games, 13 frontier models; no licence stated upstream, so not redistributed |
| Judge labels for 200 auctions | `llm_collusion/judge_labels.csv` | Earlier labelling by a language-model judge (the author's prior project) | Secondary check only: the judge saw the sellers' asks |
| Simulation runs | `outputs/popwatch/raw/` (gitignored) | `scripts/run_popwatch.py`, seeded | Regenerated exactly from seeds; tables and figures in `outputs/popwatch/` |
