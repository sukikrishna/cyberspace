#!/usr/bin/env python3
"""Download Fashion-MNIST (OpenML id 40996) and cache it as research/data/external/fashion_mnist.npz.

Parses the ARFF directly, because some scikit-learn/pandas versions fail inside
``fetch_openml`` for this dataset. Only the cached .npz is used by PopWatch E2.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import urllib.request
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "data" / "external" / "fashion_mnist.npz"
URL = "https://api.openml.org/data/v1/download/18238735/Fashion-MNIST.arff"
# SHA-256 of the parsed arrays (X uint8 70000x784, then y int64), independent of npz compression
CONTENT_SHA256 = "75979490032625d6583ff7101de6f9243d07d0a8d33d3c9b3b7e79b4c59382af"


def content_hash(X, y) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X, dtype=np.uint8).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL} ...")
    raw = urllib.request.urlopen(URL, timeout=600).read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    rows, data = [], False
    for line in io.StringIO(raw.decode("utf-8", "replace")):
        if data:
            if line.strip():
                rows.append(line)
        elif line.strip().lower().startswith("@data"):
            data = True
    A = np.loadtxt(rows, delimiter=",", dtype=np.float32)
    X, y = A[:, :-1].astype(np.uint8), A[:, -1].astype(np.int64)
    got = content_hash(X, y)
    if got != CONTENT_SHA256:
        raise SystemExit(f"content hash mismatch: got {got}, expected {CONTENT_SHA256}; the OpenML file has changed")
    np.savez_compressed(OUT, X=X, y=y)
    print(f"saved {X.shape} -> {OUT} (content hash verified)")


if __name__ == "__main__":
    main()
