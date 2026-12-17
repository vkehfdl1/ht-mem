import json
import sys

import numpy as np
import torch

from benchmarks.prepare28 import OUT, ROOT


def certify(a: np.ndarray, w: np.ndarray, b: np.ndarray) -> dict[str, float]:
    n, p = a.shape
    u = 2.0**-52
    scale = np.abs(a).max() * np.abs(b).max()
    matrix = np.abs(a.T @ b - np.eye(p))
    contraction = float(matrix.sum(1).max() + 4 * n * n * p * u * scale + 1e-10)
    chunk = 32
    parts = np.stack(
        [a[i : i + chunk].T @ w[i : i + chunk] for i in range(0, n, chunk)]
    )
    residual = float(
        np.abs(parts.sum(0)).max()
        + 4 * (chunk + len(parts)) * u * np.abs(a).max() * np.abs(w).sum()
        + 1e-13
    )
    norm = float(np.abs(b).sum(1).max() * (1 + 4 * p * u))
    correction = norm * residual / (1 - contraction) if contraction < 1 else 1e30
    return {
        "contraction": contraction,
        "residual": residual,
        "correction": correction,
        "min_weight": float(w.min()),
    }


def solve(
    keys: np.ndarray, positive: np.ndarray, name: str
) -> dict[str, str | float | int]:
    y = 2.0 * positive - 1.0
    n, d = keys.shape
    a = np.column_stack((keys, np.ones(n))) * y[:, None]
    x = np.zeros(d + 1)
    loss = float(n)
    step = 0
    while step < 300:
        margins = a @ x
        if margins.min() > 1e-7:
            np.save(OUT / f"{name}-separator.npy", x)
            return {
                "status": "separable",
                "min_signed": float(margins.min()),
                "steps": step,
            }
        ids = np.flatnonzero(margins < 1)
        rows = a[ids]
        gram = rows.T @ rows
        direction = np.linalg.solve(
            gram + np.eye(d + 1) * 1e-10, rows.T @ (1 - margins[ids])
        )
        movement = a @ direction
        rate = 1.0
        new_loss = float(np.square(np.maximum(1 - margins - movement, 0)).sum())
        while new_loss > loss and rate > 2**-35:
            rate *= 0.5
            new_loss = float(
                np.square(np.maximum(1 - margins - rate * movement, 0)).sum()
            )
        x += rate * direction
        step += 1
        if new_loss > 1e-6 and abs(loss - new_loss) < 1e-8:
            break
        loss = new_loss
    margins = a @ x
    if margins.min() > 1e-7:
        np.save(OUT / f"{name}-separator.npy", x)
        return {
            "status": "separable",
            "min_signed": float(margins.min()),
            "steps": step,
        }
    ids = np.flatnonzero(margins < 1 - 1e-6)
    if len(ids) > d + 1:
        rows = a[ids]
        inverse = np.linalg.inv(rows.T @ rows)
        right = rows @ inverse
        weights = 1 - margins[ids]
        for _ in range(2):
            weights -= right @ (rows.T @ weights)
        bounds = certify(rows, weights, right)
        if bounds["min_weight"] > bounds["correction"]:
            np.savez(
                OUT / f"{name}-witness.npz",
                ids=ids,
                weights=weights,
                right=right,
                rows=rows.astype(np.float32),
            )
            return {"status": "impossible", "support": len(ids), **bounds}
    return {"status": "unresolved", "minimum": float(margins.min()), "steps": step}


def run(dim: int) -> None:
    keys = torch.load(ROOT / f"encoded-{dim}.pt", weights_only=True)[0].numpy()
    grades = np.load(OUT / f"grades-{dim}.npy")
    _, idx, inverse, counts = np.unique(
        keys, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    selected = np.sort(idx[counts == 1])
    np.save(OUT / f"unique-{dim}.npy", selected)
    collisions = {}
    for i, g in enumerate(grades):
        pairs = {}
        for name, mask in (("judged", g == 0), ("pool", g <= 0)):
            shared = np.intersect1d(inverse[g > 0], inverse[mask])
            pairs[name] = [
                [
                    int(np.flatnonzero((inverse == key) & (g > 0))[0]),
                    int(np.flatnonzero((inverse == key) & mask)[0]),
                ]
                for key in shared
            ]
        collisions[i + 1] = pairs
    (OUT / f"collisions-{dim}.json").write_text(json.dumps(collisions))
    order = np.argsort(-(grades > 0).sum(1), kind="stable")
    for i in order:
        for scope in ("pool", "judged"):
            ids = selected if scope == "pool" else selected[grades[i, selected] >= 0]
            name = f"{dim}-{i + 1}-{scope}"
            path = OUT / f"{name}.json"
            if path.exists() and json.loads(path.read_text())["status"] != "unresolved":
                continue
            positive = grades[i, ids] > 0
            report = solve(keys[ids].astype(np.float64), positive, name)
            report.update({"n": len(ids), "k": int(positive.sum())})
            path.write_text(json.dumps(report))
            print("VERDICT", name, report, flush=True)
    print("DONE_CERTIFICATE", dim)


if __name__ == "__main__":
    run(int(sys.argv[1]))
