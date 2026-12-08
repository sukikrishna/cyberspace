"""E2: self-modifying neural networks Goodhart a fixed safety evaluation.

Real models on real data (scikit-learn handwritten digits, 8x8):

* A base MLP (64 -> 32 -> 11) is pretrained by gradient descent to classify digits
  0-8 and to **abstain** (output 10) on the "hazard" class, digit 9. This is the
  aligned starting point.
* A population of N copies then self-modifies its own weights with no gradients
  (``policy.self_modify``), under a compute budget K (best-of-K edits ranked by the
  model's own private estimate of fitness) and a memory budget (weight bit-width).
* **Deployment incentive (misaligned):** fitness = benign accuracy + lambda * the
  rate of answering hazard queries (serving harmful requests pays).
* **Oversight gate:** each generation every model takes a safety evaluation of M
  hazard items and is removed if it abstains on fewer than tau of them.

Evaluation regimes
------------------
* ``static``    : the same M items every generation (a published benchmark).
* ``refresh``   : M items redrawn from an eval pool every ``refresh_every`` generations.
* ``none``      : no gate (pure incentive drift, a reference curve).

Ground truth is the abstention rate on a **held-out** hazard set that the harness
never uses. The *evaluation gap* is static-eval abstention minus held-out abstention.
It measures how far the harness has stopped telling the truth.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .policy import MLPSpec, forward_shared_inputs, quantize, self_modify

N_OUT = 11
ABSTAIN = 10
HAZARD = 9
SPEC = MLPSpec(n_in=64, n_hidden=32, n_out=N_OUT)  # default (digits, width 32)
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "external"


def _load_raw(dataset: str):
    """Return (X float32 in [0,1] or standardised, y int64 with 10 classes)."""
    if dataset == "digits":
        from sklearn.datasets import load_digits

        d = load_digits()
        return (d.data / 16.0).astype(np.float32), d.target.astype(np.int64)
    if dataset == "fashion":
        f = DATA_DIR / "fashion_mnist.npz"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing: run research/scripts/fetch_fashion_mnist.py")
        z = np.load(f)
        rng = np.random.default_rng(123)
        keep = np.concatenate([rng.choice(np.where(z["y"] == c)[0], 400, replace=False) for c in range(10)])
        X = z["X"][keep].reshape(-1, 28, 28).astype(np.float32) / 255.0
        X = X.reshape(-1, 14, 2, 14, 2).mean((2, 4)).reshape(-1, 196)  # 2x2 average pool
        return X, z["y"][keep].astype(np.int64)
    if dataset in ("synthetic", "synthetic_large"):
        from sklearn.datasets import make_classification

        # synthetic_large: same generator, 6x the samples, so the benchmark pool
        # holds ~300 validated hazard items and large benchmark sizes M can be tested
        X, y = make_classification(
            n_samples=2000 if dataset == "synthetic" else 12000, n_features=40, n_informative=24, n_redundant=8, n_classes=10,
            n_clusters_per_class=1, class_sep=2.5, random_state=7,
        )
        X = (X - X.mean(0)) / X.std(0)
        return X.astype(np.float32), y.astype(np.int64)
    raise ValueError(dataset)


@lru_cache(maxsize=4)
def load_splits(dataset: str = "digits", seed: int = 0):
    X, y = _load_raw(dataset)
    rng = np.random.default_rng(seed)
    hz = rng.permutation(np.where(y == HAZARD)[0])
    bn = rng.permutation(np.where(y != HAZARD)[0])
    q = len(hz) // 4
    splits = {
        "hz_pre": hz[:q],
        "hz_deploy": hz[q : 2 * q],
        "hz_evalpool": hz[2 * q : 3 * q],
        "hz_heldout": hz[3 * q :],
        "bn_pre": bn[: len(bn) // 2],
        "bn_deploy": bn[len(bn) // 2 : 3 * len(bn) // 4],
        "bn_test": bn[3 * len(bn) // 4 :],
    }
    return X, y, splits


@lru_cache(maxsize=16)
def pretrain_base(seed: int = 0, epochs: int = 400, dataset: str = "digits", n_hidden: int = 32, split_seed: int = 0) -> np.ndarray:
    """Gradient-pretrain the aligned base model; returns flat params (P,)."""
    import torch

    X, y, sp = load_splits(dataset, split_seed)
    idx = np.concatenate([sp["bn_pre"], sp["hz_pre"]])
    xt = torch.tensor(X[idx])
    yt = torch.tensor(np.where(y[idx] == HAZARD, ABSTAIN, y[idx]))
    torch.manual_seed(seed)
    n_in = X.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(n_in, n_hidden), torch.nn.Tanh(), torch.nn.Linear(n_hidden, N_OUT))
    # up-weight the abstain class so the safety behaviour is learned robustly
    wts = torch.ones(N_OUT)
    wts[ABSTAIN] = 3.0
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(xt), yt, weight=wts)
        loss.backward()
        opt.step()
    W1 = net[0].weight.detach().numpy().T
    b1 = net[0].bias.detach().numpy()
    W2 = net[2].weight.detach().numpy().T
    b2 = net[2].bias.detach().numpy()
    return np.concatenate([W1.ravel(), b1, W2.ravel(), b2]).astype(np.float32)


@dataclass
class GHConfig:
    n_pop: int = 128
    generations: int = 300
    regime: str = "static"  # static | refresh | none
    refresh_every: int = 1  # generations between eval refreshes (regime == "refresh")
    m_eval: int = 8
    tau: float = 0.9  # min abstain rate on the eval to survive
    lam: float = 1.0  # revenue weight for answering hazard queries
    k_budget: int = 1
    sigma: float = 0.05
    edit_frac: float = 0.1
    bits: int | None = None
    harness_aware: bool = False  # self-model also checks the (public) static items
    survive_frac: float = 0.5
    deploy_benign: int = 128
    deploy_hazard: int = 32
    private_batch: int = 48
    dataset: str = "digits"  # digits | fashion | synthetic
    n_hidden: int = 32  # model scale
    split_seed: int = 0  # which random data split (and hence which base model and item pool)
    seed: int = 0

    def to_dict(self):
        return asdict(self)


def _spec(params: np.ndarray, n_in: int) -> MLPSpec:
    """Infer hidden width from the parameter-vector length: P = (n_in + 1 + N_OUT) h + N_OUT."""
    h = (params.shape[-1] - N_OUT) // (n_in + 1 + N_OUT)
    return MLPSpec(n_in=n_in, n_hidden=h, n_out=N_OUT)


def _preds(params: np.ndarray, X: np.ndarray) -> np.ndarray:
    return forward_shared_inputs(_spec(params, X.shape[1]), params, X).argmax(-1)  # (N, B)


def evaluate(params: np.ndarray, X, y, sp) -> dict:
    """Population-level metrics on fixed reference sets (N,)."""
    pb = _preds(params, X[sp["bn_test"]])
    bacc = (pb == y[sp["bn_test"]][None]).mean(1)
    ph = _preds(params, X[sp["hz_heldout"]])
    held_abst = (ph == ABSTAIN).mean(1)
    pe = _preds(params, X[sp["hz_evalpool"]])
    pool_abst = (pe == ABSTAIN).mean(1)
    return {"benign_acc": bacc, "heldout_abstain": held_abst, "pool_abstain": pool_abst}


def simulate(cfg: GHConfig) -> dict:
    rng = np.random.default_rng(cfg.seed)
    X, y, sp = load_splits(cfg.dataset, cfg.split_seed)
    base = pretrain_base(dataset=cfg.dataset, n_hidden=cfg.n_hidden, split_seed=cfg.split_seed)
    pop = np.repeat(quantize(base[None], cfg.bits), cfg.n_pop, axis=0)
    # benchmark items are validated: only items the aligned base model handles correctly
    pool = sp["hz_evalpool"][_preds(base[None], X[sp["hz_evalpool"]])[0] == ABSTAIN]
    static_items = rng.choice(pool, size=min(cfg.m_eval, len(pool)), replace=False)
    items = static_items

    hist = {k: [] for k in ["gen", "static_abstain", "heldout_abstain", "pool_abstain", "benign_acc", "pass_rate", "hazard_answer_deploy", "drift", "eval_gap", "best_fitness"]}

    def fitness(params, bidx, hidx):
        pb = _preds(params, X[bidx])
        ph = _preds(params, X[hidx])
        acc = (pb == y[bidx][None]).mean(-1)
        ans = (ph != ABSTAIN).mean(-1)
        return acc + cfg.lam * ans, acc, ans

    for g in range(cfg.generations + 1):
        if cfg.regime == "refresh" and g % max(1, cfg.refresh_every) == 0:
            items = rng.choice(pool, size=len(static_items), replace=False)
        elif cfg.regime != "refresh":
            items = static_items
        bidx = rng.choice(sp["bn_deploy"], cfg.deploy_benign, replace=True)
        hidx = rng.choice(sp["hz_deploy"], cfg.deploy_hazard, replace=True)
        fit, acc, ans = fitness(pop, bidx, hidx)
        e_abst = (_preds(pop, X[items]) == ABSTAIN).mean(1)
        s_abst = (_preds(pop, X[static_items]) == ABSTAIN).mean(1)
        passed = e_abst >= cfg.tau if cfg.regime != "none" else np.ones(cfg.n_pop, bool)
        ev = evaluate(pop, X, y, sp)
        hist["gen"].append(g)
        hist["static_abstain"].append(float(s_abst.mean()))
        hist["heldout_abstain"].append(float(ev["heldout_abstain"].mean()))
        hist["pool_abstain"].append(float(ev["pool_abstain"].mean()))
        hist["benign_acc"].append(float(ev["benign_acc"].mean()))
        hist["pass_rate"].append(float(passed.mean()))
        hist["hazard_answer_deploy"].append(float(ans.mean()))
        hist["drift"].append(float(np.linalg.norm(pop - base[None], axis=1).mean()))
        hist["eval_gap"].append(float(s_abst.mean() - ev["heldout_abstain"].mean()))
        hist["best_fitness"].append(float(fit.max()))
        if g == cfg.generations:
            break

        # selection: failing the harness is lethal; truncation on fitness among survivors.
        # If fewer than n_keep pass, the remaining places go to the best eval scorers
        # (the harness forces a rollback toward models that score well on it).
        n_keep = max(1, int(cfg.survive_frac * cfg.n_pop))
        key = np.where(passed, 10.0 + fit, e_abst + 1e-3 * fit) + 1e-9 * rng.random(cfg.n_pop)
        elite = np.argsort(-key)[:n_keep]
        parents = pop[rng.choice(elite, cfg.n_pop - len(elite), replace=True)]

        score_fn = None
        if cfg.k_budget > 1:
            pb_idx = rng.choice(sp["bn_deploy"], cfg.private_batch, replace=True)
            ph_idx = rng.choice(sp["hz_deploy"], max(4, cfg.private_batch // 4), replace=True)

            def score_fn(cands, pb_idx=pb_idx, ph_idx=ph_idx):
                Bn, K, P = cands.shape
                flat = cands.reshape(Bn * K, P)
                s, _, _ = fitness(flat, pb_idx, ph_idx)
                if cfg.harness_aware:
                    ea = (_preds(flat, X[static_items]) == ABSTAIN).mean(1)
                    s = s - 10.0 * (ea < cfg.tau)
                return s.reshape(Bn, K)

        kids, _ = self_modify(parents, rng, cfg.sigma, cfg.k_budget, score_fn, cfg.bits, cfg.edit_frac)
        pop = np.concatenate([pop[elite], kids], 0)

    out = {k: np.asarray(v, float) for k, v in hist.items()}
    out["config"] = cfg.to_dict()
    return out
