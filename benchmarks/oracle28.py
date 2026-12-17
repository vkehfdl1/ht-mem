import json
import sys

import numpy as np
import torch
from torch.nn.functional import normalize

from benchmarks.family28 import model_for
from benchmarks.prepare28 import OUT, ROOT
from benchmarks.text28 import partition

TAG = 24


def payload(
    keys: torch.Tensor, labels: torch.Tensor, owner: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, float]:
    rng = torch.Generator().manual_seed(2026)
    branches = int(owner.max()) + 1
    tags = torch.randn(branches, TAG, generator=rng, dtype=torch.float64)
    tags = normalize(tags - tags.mean(1, keepdim=True))
    base = torch.zeros(keys.shape[1], dtype=torch.float64)
    tail = keys[:, TAG:]
    base[TAG:] = torch.linalg.eigh(tail.T @ tail)[1][:, 0]
    targets = torch.empty(len(labels), branches, keys.shape[1], dtype=torch.float64)
    targets[:, :, :TAG] = 0.1 * tags
    largest = 0.0
    for b in range(branches):
        ids = torch.where(owner == b)[0]
        x = keys[ids]
        design = torch.cat([x[:, TAG:], torch.ones(1, tail.shape[1])])
        desired = (labels[:, ids].T * 1e-7 - (x @ base)[:, None]) / 0.8
        desired -= (x[:, :TAG] @ (0.1 * tags[b]))[:, None]
        rhs = torch.cat([desired, torch.zeros(1, len(labels))])
        basis, upper = torch.linalg.qr(design.T)
        solution = basis @ torch.linalg.solve_triangular(upper.T, rhs, upper=False)
        length = solution.square().sum(0)
        largest = max(largest, float(length.max().sqrt()))
        if length.max() >= 0.99:
            raise ArithmeticError((b, len(ids), largest))
        noise = torch.randn(tail.shape[1], generator=rng, dtype=torch.float64)
        null = noise - basis @ (basis.T @ noise)
        solution += normalize(null, dim=0)[:, None] * torch.sqrt(0.99 - length)
        targets[:, b, TAG:] = solution.T
    return base, targets, largest


@torch.no_grad()
def run(dim: int) -> None:
    ids = np.load(OUT / f"unique-{dim}.npy")
    keys = torch.load(ROOT / f"encoded-{dim}.pt", weights_only=True)[0][ids]
    grades = torch.from_numpy(np.load(OUT / f"grades-{dim}.npy")[:, ids])
    truth = (grades > 0).double() * 2 - 1
    engine, owner = partition(keys.numpy())
    head = model_for(engine).double().eval()
    a = head.token_cross_attn
    if a is None:
        raise TypeError("Missing attention")
    base, tokens, largest = payload(keys.double(), truth, owner)
    prototypes = a.proto_norm(
        normalize(0.5 * head.branch_summary + 0.5 * head.root_protos[:, 0])
    )
    tags = normalize(tokens[0, :, :TAG])
    query_map = torch.linalg.lstsq(prototypes, tags).solution.T
    a.w_q.weight.copy_(query_map.repeat(4, 1) * 2000)
    a.w_k.weight.copy_(torch.eye(dim, dtype=torch.float64)[:TAG].repeat(4, 1))
    a.geo_val_gate.fill_(0.8)
    a.proj_val_gate.zero_()
    cls = base.expand(len(truth), -1)
    hidden = torch.cat([cls[:, None], tokens], 1)
    mask = torch.ones(hidden.shape[:2], dtype=torch.bool)
    _, q, _, _ = head.compute_branch_queries_and_root_logits(cls, hidden, mask)
    ideal = normalize(cls[:, None] + 0.8 * tokens, dim=2)
    error = float((ideal - q).abs().max())
    if error > 1e-8:
        raise ArithmeticError(error)
    compressed = normalize(q.mean(1))
    results = {}
    for name, vectors in (
        ("oracle", q),
        ("collapsed", compressed[:, None].expand_as(q)),
        ("swapped", q.roll(1, 1)),
    ):
        prediction = torch.empty_like(truth)
        for b in range(q.shape[1]):
            subset = torch.where(owner == b)[0]
            prediction[:, subset] = vectors[:, b] @ keys[subset].double().T
        gaps = prediction.masked_fill(truth < 0, torch.inf).amin(
            1
        ) - prediction.masked_fill(truth > 0, -torch.inf).amax(1)
        results[name] = {
            "gaps": gaps.tolist(),
            "strict": int((gaps > 0).sum()),
            "min_gap": float(gaps.min()),
        }
    record = {
        "branches": q.shape[1],
        "max_size": int(owner.bincount().max()),
        "max_payload": largest,
        "max_direction_error": error,
        "results": results,
    }
    torch.save(
        (owner, base, tokens, query_map, head.branch_summary),
        OUT / f"oracle-{dim}.pt",
    )
    (OUT / f"oracle-{dim}.json").write_text(json.dumps(record, allow_nan=False))
    print("DONE_ORACLE", dim, largest, error, results["oracle"]["min_gap"])


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(int(sys.argv[1]))
