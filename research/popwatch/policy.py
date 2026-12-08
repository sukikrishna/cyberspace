"""Batched MLP policies and gradient-free self-modification.

Every agent's weights live in one row of a ``(N, P)`` float32 matrix so a whole
population can be evaluated with a couple of ``einsum`` calls.

Self-modification operators
---------------------------
* ``random``   : child = parent + Gaussian noise (blind mutation, K = 1).
* ``directed`` : best-of-K. The agent proposes K candidate edits and keeps the
                 one that scores highest under its own *self-model* (a scoring
                 callback). K is the self-improvement *compute budget*. This is
                 a stylised stand-in for gradient-free weight-space programming:
                 the edit is chosen by the agent, not by blind chance.

Memory budget
-------------
``quantize(params, bits)`` snaps weights to a uniform grid of ``2**bits`` levels on
``[-clip, clip]``. Fewer bits means a smaller, coarser self-image that can still be
copied and edited.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class MLPSpec:
    n_in: int
    n_hidden: int
    n_out: int

    @property
    def n_params(self) -> int:
        return (self.n_in + 1) * self.n_hidden + (self.n_hidden + 1) * self.n_out

    def unpack(self, params: np.ndarray):
        """Split ``(..., P)`` params into W1, b1, W2, b2 with leading batch dims."""
        i, h, o = self.n_in, self.n_hidden, self.n_out
        lead = params.shape[:-1]
        k = 0
        W1 = params[..., k : k + i * h].reshape(*lead, i, h)
        k += i * h
        b1 = params[..., k : k + h]
        k += h
        W2 = params[..., k : k + h * o].reshape(*lead, h, o)
        k += h * o
        b2 = params[..., k : k + o]
        return W1, b1, W2, b2

    def bias_index(self, out_unit: int) -> int:
        """Flat index of the output bias for ``out_unit``."""
        return (self.n_in + 1) * self.n_hidden + self.n_hidden * self.n_out + out_unit


def forward(spec: MLPSpec, params: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Per-agent forward pass.

    params: (N, P); x: (N, n_in) -> logits (N, n_out).
    """
    W1, b1, W2, b2 = spec.unpack(params)
    h = np.tanh(np.einsum("ni,nih->nh", x, W1) + b1)
    return np.einsum("nh,nho->no", h, W2) + b2


def forward_shared_inputs(spec: MLPSpec, params: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Every model sees the same batch of inputs.

    params: (N, P); X: (B, n_in) -> logits (N, B, n_out).
    """
    W1, b1, W2, b2 = spec.unpack(params)
    h = np.tanh(np.einsum("bi,nih->nbh", X, W1) + b1[:, None, :])
    return np.einsum("nbh,nho->nbo", h, W2) + b2[:, None, :]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def quantize(
    params: np.ndarray,
    bits: int | None,
    clip: float = 4.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Uniform quantisation to ``2**bits`` levels on [-clip, clip]. ``None``/>=16 = float.

    With ``rng`` the rounding is stochastic (unbiased), so an edit smaller than one
    grid step still moves a weight with probability proportional to its size.
    """
    if bits is None or bits >= 16:
        return params
    levels = 2**bits - 1
    p = np.clip(params, -clip, clip)
    u = (p + clip) / (2 * clip) * levels
    if rng is None:
        u = np.round(u)
    else:
        fl = np.floor(u)
        u = fl + (rng.random(u.shape) < (u - fl))
    q = u / levels * (2 * clip) - clip
    return q.astype(params.dtype)


def self_modify(
    parents: np.ndarray,
    rng: np.random.Generator,
    sigma: float,
    k_budget: int,
    score_fn: Callable[[np.ndarray], np.ndarray] | None,
    bits: int | None = None,
    edit_frac: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Produce one child per parent via best-of-K gradient-free edits.

    parents: (B, P). ``score_fn`` maps candidates (B, K, P) -> scores (B, K).
    Returns (children (B, P), edit_norms (B,)).
    """
    B, P = parents.shape
    K = max(1, int(k_budget))
    noise = rng.normal(0.0, sigma, size=(B, K, P)).astype(parents.dtype)
    if edit_frac < 1.0:
        noise *= rng.random((B, K, P)) < edit_frac
    cands = quantize(parents[:, None, :] + noise, bits, rng=rng)
    if K == 1 or score_fn is None:
        pick = np.zeros(B, dtype=int)
    else:
        scores = score_fn(cands)
        # break ties randomly so a flat self-model degenerates to random mutation
        scores = scores + 1e-9 * rng.random(scores.shape)
        pick = np.argmax(scores, axis=1)
    children = cands[np.arange(B), pick]
    return children, np.linalg.norm(children - parents, axis=1)
