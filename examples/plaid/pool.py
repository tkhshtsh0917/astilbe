"""The document vectors of a store pooled by Ward clustering at a factor of 2 and of 3, kept on disk.

    python pool.py --store STORE --out POOLED

Writes POOLED/ward2.vectors.npy, POOLED/ward2.offsets.npy and the same for ward3. The clusters are those of
``astilbe.scoring.reduce.ward``; the linkage of a window is computed once and cut twice. POOLED must not exist.
Runs in the environment of astilbe.
"""

from __future__ import annotations

import argparse
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from astilbe.scoring import phrases, stores
from astilbe.scoring.reduce import WINDOW

FACTORS = (2, 3)


def pooled(vectors: np.ndarray) -> list[np.ndarray]:
    """One document's pooled vectors at each factor."""
    pieces: list[list[np.ndarray]] = [[] for _ in FACTORS]
    for start in range(0, len(vectors), WINDOW):
        window = vectors[start : start + WINDOW].astype(np.float64)
        tree = linkage(window, method="ward") if len(window) > 1 else None
        for factor, found in zip(FACTORS, pieces, strict=True):
            if tree is None:
                found.append(window.astype(np.float32))
                continue
            labels = fcluster(tree, t=math.ceil(len(window) / factor), criterion="maxclust") - 1
            found.append(phrases.pooled(window, labels))

    return [np.concatenate(found) for found in pieces]


def write(prefix: Path, raw: Path, lengths: list[int], dim: int) -> None:
    """The streamed vectors as PREFIX.vectors.npy and their offsets."""
    vectors = np.memmap(raw, dtype=np.float32, mode="r", shape=(sum(lengths), dim))
    np.save(f"{prefix}.vectors.npy", vectors)
    np.save(f"{prefix}.offsets.npy", np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))
    raw.unlink()


def main() -> None:
    """Pools every document of the store."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    documents = stores.open_tokens(args.store, "documents")
    args.out.mkdir(parents=True)

    raw = [args.out / f"ward{factor}.bin" for factor in FACTORS]
    lengths: list[list[int]] = [[] for _ in FACTORS]
    handles = [path.open("wb") for path in raw]
    texts = (np.asarray(documents.text(i), dtype=np.float32) for i in range(len(documents)))
    with Pool() as pool:
        for arms in pool.imap(pooled, texts, chunksize=16):
            for vectors, handle, counts in zip(arms, handles, lengths, strict=True):
                handle.write(np.ascontiguousarray(vectors, dtype=np.float32).tobytes())
                counts.append(len(vectors))
    for handle in handles:
        handle.close()

    for factor, path, counts in zip(FACTORS, raw, lengths, strict=True):
        write(args.out / f"ward{factor}", path, counts, documents.vectors.shape[1])
        print(f"ward{factor}: {np.mean(counts):.2f} vectors per document", flush=True)


if __name__ == "__main__":
    main()
