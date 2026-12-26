"""Fusion of multi-vector, dense and sparse scores.

    astilbe fuse select --out SELECTED.json SET=SETDIR:SCORES_DIR ...
    astilbe fuse apply --selected SELECTED.json --out RESULT.json SET=SETDIR:SCORES_DIR ...

SCORES_DIR holds ``multi.npy``, ``dense.npy``, ``sparse.npy`` and ``multi-idf.npy``, or some of them: the
``(queries, documents)`` matrices of ``astilbe score`` for one set, all in the set's order. ``select`` tries the
arms that every set has the matrices for, and ``apply`` stops when a set lacks a matrix that the selected arms
need. The fused score is ``m + lambda * c + mu * z`` with ``m`` the mean MaxSim, ``c`` the cosine and ``z`` the
sparse score over its query's best one; the weighted sum and the scaling of ``z`` are this project's choices.
``rrf`` is reciprocal rank fusion with k = 60 (Cormack, Clarke and Büttcher, SIGIR 2009) and ``rdr`` the readout
of Recursive Dense Retrieval (Erker et al., arXiv 2612.18472: each list's top 200 softmaxed at temperature 0.05,
then averaged), both over the models that every set has, two at least; they have no weights to choose. ``select``
picks each arm's weights on the given (development) sets by the mean of their nDCG@10, preferring the smaller
weights when two choices differ by less than 0.001; ``apply`` scores each set once with the chosen weights. The
output must not exist.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from astilbe.scoring import metrics
from astilbe.scoring.sets import Qrels, read_set

LAMBDAS = [0, 0.25, 0.5, 0.75, 1, 1.5, 2]
MUS = [0, 0.1, 0.2, 0.3, 0.5, 1]
TIE = 0.001
RRF_K = 60
RDR_DEPTH, RDR_TEMPERATURE = 200, 0.05
MODELS = ("multi", "dense", "sparse")
READOUTS = ("rrf", "rdr")
NEEDS: dict[str, tuple[str, ...]] = {
    "multi": ("multi",),
    "dense": ("dense",),
    "sparse": ("sparse",),
    "multi-idf": ("multi-idf",),
    "mv+d": ("multi", "dense"),
    "mv+s": ("multi", "sparse"),
    "d+s": ("dense", "sparse"),
    "mv+d+s": ("multi", "dense", "sparse"),
}


def load(argument: str) -> tuple[str, dict[str, np.ndarray], list[str], list[str], Qrels]:
    """``NAME=SETDIR:SCORES_DIR`` as the set's name, its matrices, query ids, document ids and qrels."""
    name, paths = argument.split("=", 1)
    set_dir, scores_dir = (Path(part) for part in paths.split(":", 1))
    corpus, queries, qrels = read_set(set_dir)
    matrices = {path.stem: np.load(path) for path in scores_dir.glob("*.npy")}
    for key, matrix in matrices.items():
        if matrix.shape != (len(queries), len(corpus)):
            raise ValueError(f"{scores_dir / key}.npy is {matrix.shape}, the set is {len(queries)} x {len(corpus)}")

    return name, matrices, list(queries), list(corpus), qrels


def scaled_sparse(sparse: np.ndarray) -> np.ndarray:
    """Sparse scores over each query's largest; a query matching nothing keeps zeros."""
    largest = sparse.max(axis=1, keepdims=True)
    return np.divide(sparse, largest, out=np.zeros_like(sparse), where=largest > 0)


def rrf(matrices: list[np.ndarray]) -> np.ndarray:
    """Reciprocal rank fusion ``sum 1 / (k + rank)``, ranks from 1."""
    fused = np.zeros_like(matrices[0])
    for matrix in matrices:
        ranks = np.argsort(np.argsort(-matrix, axis=1, kind="stable"), axis=1) + 1
        fused += 1.0 / (RRF_K + ranks)
    return fused


def rdr_readout(matrices: list[np.ndarray]) -> np.ndarray:
    """The readout of Recursive Dense Retrieval: each method's top 200 softmaxed at temperature 0.05, averaged."""
    fused = np.zeros_like(matrices[0], dtype=np.float64)
    for matrix in matrices:
        depth = min(RDR_DEPTH, matrix.shape[1])
        top = np.argpartition(-matrix, depth - 1, axis=1)[:, :depth]
        values = np.take_along_axis(matrix, top, axis=1).astype(np.float64) / RDR_TEMPERATURE
        weights = np.exp(values - values.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        np.put_along_axis(fused, top, np.take_along_axis(fused, top, axis=1) + weights, axis=1)
    return (fused / len(matrices)).astype(np.float32)


def arm_scores(
    arm: str, matrices: dict[str, np.ndarray], lam: float, mu: float, models: tuple[str, ...] = MODELS
) -> np.ndarray:
    """The scores of one arm with weights ``lam`` (dense) and ``mu`` (sparse), or a readout over ``models``."""
    found = {name: matrices[name] for name in (models if arm in READOUTS else NEEDS[arm])}
    if "sparse" in found:
        found["sparse"] = scaled_sparse(found["sparse"])
    if arm in READOUTS:
        return (rrf if arm == "rrf" else rdr_readout)([found[name] for name in models])

    m, c, z = (found.get(name, np.zeros(0)) for name in MODELS)
    fused = {
        "multi": lambda: m,
        "dense": lambda: c,
        "sparse": lambda: z,
        "multi-idf": lambda: matrices["multi-idf"],
        "mv+d": lambda: m + lam * c,
        "mv+s": lambda: m + mu * z,
        "d+s": lambda: c + mu * z,
        "mv+d+s": lambda: m + lam * c + mu * z,
    }
    return fused[arm]()


def grid(arm: str) -> list[tuple[float, float]]:
    """The ``(lambda, mu)`` pairs tried for an arm."""
    lambdas = LAMBDAS if arm in ("mv+d", "mv+d+s") else [0]
    mus = MUS if arm in ("mv+s", "d+s", "mv+d+s") else [0]
    return list(itertools.product(lambdas, mus))


def per_set(arm: str, loaded: list[Any], lam: float, mu: float, models: tuple[str, ...] = MODELS) -> dict[str, float]:
    """Mean nDCG@10 of each set under one arm and one pair of weights."""
    return {
        name: float(metrics.ndcg_per_query(arm_scores(arm, matrices, lam, mu, models), queries, docs, qrels).mean())
        for name, matrices, queries, docs, qrels in loaded
    }


def shared_models(loaded: list[Any]) -> tuple[str, ...]:
    """The models whose scores every set has."""
    return tuple(name for name in MODELS if all(name in matrices for _, matrices, *_ in loaded))


def arms(loaded: list[Any]) -> list[str]:
    """The arms every set has the matrices for; the readouts need two models."""
    found = [arm for arm, needed in NEEDS.items() if all(set(needed) <= set(matrices) for _, matrices, *_ in loaded)]
    return found + (list(READOUTS) if len(shared_models(loaded)) > 1 else [])


def check_matrices(chosen: dict[str, Any], loaded: list[Any]) -> None:
    """Stops when a set lacks a matrix that the selected arms need.

    Raises:
        SystemExit: naming the set and the missing matrices.
    """
    needed = {name for arm, value in chosen.items() for name in value.get("models", NEEDS.get(arm, MODELS))}
    for name, matrices, *_ in loaded:
        missing = sorted(needed - set(matrices))
        if missing:
            raise SystemExit(
                f"{name} has no {', '.join(f'{key}.npy' for key in missing)}, which the selected arms need"
            )


def select(loaded: list[Any]) -> dict[str, Any]:
    """Each arm's weights chosen on the mean over the sets, with every grid point recorded.

    Raises:
        SystemExit: when no arm has its matrices in every set.
    """
    present = [set(matrices) for _, matrices, *_ in loaded]
    for name in sorted(set.union(*present) - set.intersection(*present)):
        lacking = [label for label, matrices, *_ in loaded if name not in matrices]
        print(f"{name}.npy is not used: missing in {', '.join(lacking)}", flush=True)
    tried_arms = arms(loaded)
    if not tried_arms:
        raise SystemExit("no arm has its matrices in every set: the scores folders need multi.npy or sparse.npy")

    models = shared_models(loaded)
    chosen: dict[str, Any] = {}
    for arm in tried_arms:
        tried = [(lam, mu, per_set(arm, loaded, lam, mu, models)) for lam, mu in grid(arm)]
        means = [float(np.mean(list(values.values()))) for _, _, values in tried]
        near = [i for i, value in enumerate(means) if value > max(means) - TIE]
        best = min(near, key=lambda i: (tried[i][0] + tried[i][1], tried[i][0], tried[i][1]))
        chosen[arm] = {
            "lambda": tried[best][0],
            "mu": tried[best][1],
            "mean": means[best],
            "sets": tried[best][2],
            "grid": [{"lambda": lam, "mu": mu, "mean": mean} for (lam, mu, _), mean in zip(tried, means, strict=True)],
        }
        if arm in READOUTS:
            chosen[arm]["models"] = list(models)
        print(arm, chosen[arm]["lambda"], chosen[arm]["mu"], round(means[best], 4), flush=True)

    return chosen


def main(argv: list[str] | None = None) -> None:
    """``astilbe fuse``: ``select`` writes the chosen weights, ``apply`` the scores of each arm."""
    parser = argparse.ArgumentParser(
        prog="astilbe fuse",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("command", choices=["select", "apply"])
    parser.add_argument("--selected", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("sets", nargs="+", help="NAME=SETDIR:SCORES_DIR")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    loaded = [load(argument) for argument in args.sets]
    if args.command == "select":
        result: dict[str, Any] = select(loaded)
    else:
        chosen = json.loads(args.selected.read_text(encoding="utf-8"))
        check_matrices(chosen, loaded)
        result = {
            arm: {
                **weights,
                "sets": per_set(arm, loaded, weights["lambda"], weights["mu"], tuple(weights.get("models", MODELS))),
            }
            for arm, weights in chosen.items()
        }
        for value in result.values():
            value.pop("grid", None)
            value["mean"] = float(np.mean(list(value["sets"].values())))
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
