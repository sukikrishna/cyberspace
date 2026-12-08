#!/usr/bin/env python3
"""Download Fashion-MNIST (OpenML id 40996) and cache it as research/data/external/fashion_mnist.npz.

Parses the ARFF directly, because some scikit-learn/pandas versions fail inside
``fetch_openml`` for this dataset. Only the cached .npz is used by PopWatch E2.
"""

from __future__ import annotations

import gzip
import io
import urllib.request
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "data" / "external" / "fashion_mnist.npz"
URL = "https://api.openml.org/data/v1/download/18238735/Fashion-MNIST.arff"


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
    np.savez_compressed(OUT, X=X, y=y)
    print(f"saved {X.shape} -> {OUT}")


if __name__ == "__main__":
    main()
