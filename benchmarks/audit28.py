import hashlib
import json
import math

import numpy as np
import torch

from benchmarks.prepare28 import OUT, ROOT


def family(dim: int) -> None:
    bits, q, keys = torch.load(OUT / f"family-{dim}.pt", weights_only=True)
    m = dim - 2
    k = dim // 2 + 1
    answers = (bits.flatten(1) > 0).numpy()
    if not np.all(answers.sum(1) == k):
        raise ValueError("Wrong cardinality")
    if dim == 12 and len(np.unique(answers, axis=0)) != math.comb(2 * m, k):
        raise ValueError("Not exhaustive")
    y = bits.double()
    a = 8 * 0.64 / math.sqrt(0.64 + 0.36 / m)
    z = a * (0.36 / 0.64) * y.mean(2) / math.sqrt(m)
    b = torch.exp(-2 * a + z.flip(1) - z)
    h = torch.exp(-a - z)
    raw = torch.zeros_like(q, dtype=torch.float64)
    raw[:, :, :m] = (y + b[:, :, None] * y.flip(1)) * (0.6 / math.sqrt(m))
    raw[:, :, m] = 0.8 * (1 - b) * torch.tensor([1, -1])
    raw[:, :, -1] = h
    raw = 0.5 * torch.nn.functional.normalize(raw, dim=2)
    raw[:, :, -1] += 1
    exact = torch.nn.functional.normalize(raw, dim=2)
    difference = float((q - exact).abs().max())
    if difference > 1e-5:
        raise ArithmeticError(difference)
    values = (0.6 * exact[:, :, :m]).clone()
    values[:, 0] += 0.8 * exact[:, 0, m, None]
    values[:, 1] -= 0.8 * exact[:, 1, m, None]
    margin = float(
        (
            values.masked_fill(y < 0, torch.inf).flatten(1).amin(1)
            - values.masked_fill(y > 0, -torch.inf).flatten(1).amax(1)
        ).min()
    )
    if not margin > 0.143 / math.sqrt(m):
        raise ArithmeticError(margin)
    print("FAMILY_AUDIT", dim, len(y), margin, difference)
    if dim != 12:
        return
    for seed in (42, 43, 44):
        truth, vectors, rows = torch.load(OUT / f"heldout-{seed}.pt", weights_only=True)
        torch.testing.assert_close(rows, keys, rtol=0, atol=0)
        torch.testing.assert_close(truth, bits[4096:], rtol=0, atol=0)
        scores = np.einsum(
            "bsd,bid->sbi", vectors.numpy().transpose(1, 0, 2), rows.numpy()
        )
        top = np.argsort(-scores.reshape(len(truth), -1), axis=1)[:, :k]
        if not np.take_along_axis(answers[4096:], top, axis=1).all():
            raise ArithmeticError(seed)


def check_hull(x: np.ndarray, sign: np.ndarray, stem: str) -> float:
    with np.load(OUT / f"{stem}-witness.npz") as z:
        selected, w, right = z["ids"], z["weights"], z["right"]
        signed = np.column_stack([x[selected], np.ones(len(selected))])
        signed *= sign[selected, None]
        np.testing.assert_array_equal(z["rows"], signed)
    n, d = signed.shape
    eps = 2.0**-52
    error = right.T @ signed - np.eye(d)
    limit = (
        np.abs(error).sum(0).max()
        + 8 * eps * n**2 * d * np.abs(right).max() * np.abs(signed).max()
    )
    terms = np.array([w[i : i + 64] @ signed[i : i + 64] for i in range(0, n, 64)])
    bound = (
        np.abs(terms.sum(0)).max()
        + 8 * eps * (64 + len(terms)) * np.abs(w).sum() * np.abs(signed).max()
    )
    if limit >= 0.5 or not np.isfinite(limit):
        raise ArithmeticError(stem)
    needed = 1.001 * np.abs(right).sum(1).max() * bound / (1 - limit)
    if not w.min() > needed:
        raise ArithmeticError((stem, w.min(), needed))
    return float(w.min() / needed)


def text(dim: int, grades: np.ndarray, keep: np.ndarray) -> dict[str, list[float]]:
    deltas = {}
    successes = {}
    discount = 1 / np.log2(np.arange(2, 12))
    for seed in (42, 43, 44):
        stem = f"text-{dim}-{seed}"
        results = json.loads((OUT / f"{stem}.json").read_text())
        scores = torch.load(OUT / f"{stem}.pt", weights_only=True)
        for name, matrix in scores.items():
            ndcg = []
            for j, values in enumerate(matrix.numpy()):
                g = grades[j + 30]
                ids = np.lexsort((np.arange(len(g)), -values))[:10]
                gains = np.maximum(g, 0)
                score = (gains[ids] @ discount) / (np.sort(gains)[::-1][:10] @ discount)
                if abs(score - results[name][j]["ndcg"]) > 1e-10:
                    raise ArithmeticError(stem)
                for scope, subset in (
                    ("unique", keep),
                    ("original", np.arange(len(g))),
                    ("judged", keep[g[keep] >= 0]),
                ):
                    pos = g[subset] > 0
                    hit = values[subset[pos]].min() > values[subset[~pos]].max()
                    successes.setdefault(name + "_" + scope, []).append(int(hit))
                ndcg.append(score)
            deltas.setdefault(name, []).append(ndcg)
    report = {}
    for name, data in deltas.items():
        d = np.mean(deltas["tree"], 0) - np.mean(data, 0)
        samples = np.random.default_rng(28).choice(d, size=(10000, len(d))).mean(1)
        report[name] = [
            float(np.mean(data)),
            float(d.mean()),
            *np.quantile(samples, [0.025, 0.975]).tolist(),
        ]
    (OUT / f"hits-{dim}.json").write_text(json.dumps(successes))
    return report


def real(dim: int) -> None:
    keys = torch.load(ROOT / f"encoded-{dim}.pt", weights_only=True)[0].numpy()
    meta = json.loads((OUT / f"input-{dim}.json").read_text())
    if hashlib.sha256(keys.tobytes()).hexdigest() != meta["key_sha256"]:
        raise ValueError("Changed input keys")
    grades = np.load(OUT / f"grades-{dim}.npy")
    keep = np.load(OUT / f"unique-{dim}.npy")
    summary = {}
    ratios = []
    for scope in ("pool", "judged"):
        impossible, possible = [], []
        for topic, g in enumerate(grades, 1):
            subset = keep if scope == "pool" else keep[g[keep] >= 0]
            x = keys[subset].astype(np.float64)
            sign = np.where(g[subset] > 0, 1.0, -1.0)
            stem = f"{dim}-{topic}-{scope}"
            result = json.loads((OUT / f"{stem}.json").read_text())
            if result["k"] != int((sign > 0).sum()) or len(x) != result["n"]:
                raise ValueError(stem)
            if result["status"] == "separable":
                u = np.load(OUT / f"{stem}-separator.npy")
                error = 8 * dim * 2**-52 * (np.abs(x) @ np.abs(u[:-1]) + abs(u[-1]))
                if not np.all(sign * (x @ u[:-1] + u[-1]) > error):
                    raise ArithmeticError(stem)
                possible.append(topic)
            elif result["status"] == "impossible":
                ratios.append(check_hull(x, sign, stem))
                impossible.append(topic)
            else:
                raise ArithmeticError(stem)
        summary[scope] = {"impossible": impossible, "possible": possible}
    owner, base, tokens, mapping, prototypes = torch.load(
        OUT / f"oracle-{dim}.pt", weights_only=True
    )
    targets = torch.from_numpy(grades[:, keep] > 0)
    expected = torch.nn.functional.normalize(base + 0.8 * tokens, dim=2)
    all_scores = torch.empty(targets.shape, dtype=torch.float64)
    for i in range(len(prototypes)):
        ids = torch.where(owner == i)[0]
        block = torch.from_numpy(keys[keep[ids.numpy()]]).double()
        all_scores[:, ids] = expected[:, i] @ block.T
    if not torch.all((all_scores > 0) == targets) or all_scores.abs().min() < 1e-8:
        raise ArithmeticError("Oracle sign check")
    queries = torch.nn.functional.layer_norm(prototypes, (dim,)) @ mapping.T
    hidden = torch.cat([base.expand(50, 1, dim), tokens], dim=1)
    tag_keys = torch.nn.functional.layer_norm(hidden, (dim,))[:, :, :24]
    logits = queries @ tag_keys.transpose(1, 2)
    top = (logits * (2000 / math.sqrt(24))).topk(2)
    if not (top.indices[:, :, 0] == torch.arange(256) + 1).all():
        raise ArithmeticError("Tag mismatch")
    lower = float((top.values[:, :, 0] - top.values[:, :, 1]).min()) - 16
    if lower < 50:
        raise ArithmeticError(lower)
    summary["tag_gap"] = lower
    summary["minimum_certificate_ratio"] = min(ratios)
    summary["text"] = text(dim, grades, keep)
    (OUT / f"audit-{dim}.json").write_text(json.dumps(summary, allow_nan=False))
    print("REAL_AUDIT", dim, len(ratios), min(ratios), lower, summary["text"])


if __name__ == "__main__":
    torch.set_num_threads(4)
    for dimension in (12, 768, 1024):
        family(dimension)
    for dimension in (768, 1024):
        real(dimension)
    print("DONE_AUDIT")
