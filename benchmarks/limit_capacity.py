import csv
import json
from importlib.metadata import version
from pathlib import Path
from typing import Final

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from numpy.typing import NDArray
from scipy.optimize import linprog

from ht_mem import TopKLoRAEncoder

REVISION: Final = "956e57a6a8610ec202518d3bad337e1d33877025"
MODEL: Final = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
OUTPUT: Final = Path("docs/results/track21")
Matrix = NDArray[np.float64]


def records(name: str) -> list[dict[str, str]]:
    path = hf_hub_download(
        "orionweller/LIMIT-small",
        f"{name}.jsonl",
        repo_type="dataset",
        revision=REVISION,
    )
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def circle_margins(signs: Matrix) -> Matrix:
    theta = np.arange(signs.shape[1]) * (2 * np.pi / signs.shape[1])
    keys = np.column_stack(
        (np.cos(theta), np.sin(theta), np.cos(2 * theta), np.sin(2 * theta))
    ) / np.sqrt(2)
    a, b = theta[np.where(signs > 0)[1].reshape(-1, 2)].T
    weights = np.column_stack(
        (
            np.cos(a) + np.cos(b),
            np.sin(a) + np.sin(b),
            -0.5 * np.cos(a + b),
            -0.5 * np.sin(a + b),
        )
    )
    scores = (weights / np.linalg.norm(weights, axis=1, keepdims=True)) @ keys.T
    return np.min(np.where(signs > 0, scores, np.inf), axis=1) - np.max(
        np.where(signs < 0, scores, -np.inf), axis=1
    )


def margin(keys: Matrix, labels: Matrix) -> float:
    features = np.column_stack((keys, np.ones(len(keys))))
    signed = labels[:, None] * features
    result = linprog(
        np.r_[np.zeros(features.shape[1]), -1.0],
        A_ub=np.column_stack((-signed, np.ones(len(keys)))),
        b_ub=np.zeros(len(keys)),
        bounds=(-1.0, 1.0),
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    if not result.success:
        raise ArithmeticError(result.message)
    actual = float(np.min(signed @ result.x[:-1]))
    if abs(actual + result.fun) > 1e-7 or 1e-8 < actual < 1e-6:
        raise ArithmeticError("Ambiguous numerical margin")
    return actual


def oracle(keys: Matrix, signs: Matrix, groups: list[NDArray[np.int64]]) -> Matrix:
    scores: list[Matrix] = []
    for group in groups:
        patterns, inverse = np.unique(signs[:, group], axis=0, return_inverse=True)
        margins = np.array([margin(keys[group], pattern) for pattern in patterns])
        scores.append(margins[inverse])
    return np.stack(scores).min(axis=0)


def main() -> None:
    torch.set_num_threads(4)
    docs = records("corpus")
    doc_ids = {row["_id"]: i for i, row in enumerate(docs)}
    qids = {q["_id"]: i for i, q in enumerate(records("queries"))}
    signs = -np.ones((len(qids), len(docs)))
    for row in records("qrels"):
        if int(row["score"]) > 0:
            signs[qids[row["query-id"]], doc_ids[row["corpus-id"]]] = 1
    if not np.all((signs > 0).sum(axis=1) == 2):
        raise ValueError("Expected two distinct positives per query")
    model = snapshot_download(
        "BAAI/bge-small-en-v1.5",
        revision=MODEL,
        allow_patterns=["*.json", "model.safetensors", "vocab.txt"],
    )
    encoder = TopKLoRAEncoder(model_name=model, device=torch.device("cpu"))
    vectors = encoder.encode_documents([d["text"] for d in docs]).double().numpy()
    u, s, _ = np.linalg.svd(vectors - vectors.mean(axis=0), full_matrices=False)
    results = {"circle4_gap": circle_margins(signs)}
    if results["circle4_gap"].min() <= 0:
        raise ArithmeticError("Constructed pair did not strictly outrank negatives")
    for d in (4, 8, 16):
        projected = u[:, :d] * s[:d]
        keys = projected / np.linalg.norm(projected, axis=1, keepdims=True)
        flat = oracle(keys, signs, [np.arange(len(keys))])
        results[f"d{d}_flat"] = flat
        for seed in (42, 43, 44):
            order = np.random.default_rng(seed).permutation(len(keys))
            previous = flat
            groups = [order]
            for count in (2, 4, 8):
                groups = [part for group in groups for part in np.array_split(group, 2)]
                local = oracle(keys, signs, groups)
                if np.any(local < previous - 1e-7):
                    raise ArithmeticError(
                        "Nested refinement reduced the optimal margin"
                    )
                results[f"d{d}_b{count}_s{seed}"] = local
                previous = local
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "limit.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["qid", *results])
        writer.writerows(zip(qids, *results.values(), strict=True))
    report = {
        "revision": REVISION,
        "model": MODEL,
        "scipy": version("scipy"),
        "queries": len(qids),
        "documents": len(docs),
        "min_circle_gap": float(results["circle4_gap"].min()),
        "strictly_realizable": {
            key: int((value > 1e-7).sum()) for key, value in results.items()
        },
    }
    print(json.dumps(report))
    (OUTPUT / "limit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
