import json
import math
from itertools import combinations

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize

from benchmarks.prepare28 import OUT
from ht_mem import ContentAddressedTextTreeModule, HTMemConfig, HTMemEngine


def model_for(engine: HTMemEngine) -> ContentAddressedTextTreeModule:
    idx = engine.index
    if (
        idx.root_protos_np is None
        or idx.root_proto_mask_np is None
        or idx.branch_summary_np is None
        or idx.branch_leaf_centroids_np is None
        or idx.branch_leaf_valid_np is None
    ):
        raise ValueError("Unbuilt tree")
    head = ContentAddressedTextTreeModule(
        idx.dim,
        idx.root_protos_np,
        idx.root_proto_mask_np,
        idx.branch_summary_np,
        idx.branch_leaf_centroids_np,
        idx.branch_leaf_valid_np,
        dropout=0,
        use_leaf_token_routing=False,
        use_leaf_token_attn=False,
    )
    head.path_weight.requires_grad_(False).zero_()
    return head


def geometry(dim: int) -> tuple[ContentAddressedTextTreeModule, torch.Tensor]:
    m = dim - 2
    docs = torch.zeros(2, m, dim)
    docs[:, :, :m] = 0.6 * torch.eye(m)
    docs[0, :, m] = 0.8
    docs[1, :, m] = -0.8
    engine = HTMemEngine(
        HTMemConfig(
            n_branches=2,
            n_prototypes=1,
            root_overlap_mode="none",
            free_slot_leaf_fill=False,
            device="cpu",
            partitioner="balanced_kmeans",
            head_type="cross_attn",
            use_leaf_token_attn=False,
            use_leaf_token_routing=False,
        )
    ).fit_index(docs.flatten(0, 1).numpy())
    idx = engine.index
    head = model_for(engine)
    if idx.doc_keys_np is None or idx.leaf_branch_ids is None:
        raise ValueError(dim)
    for i in range(2 * m):
        ((branch, _, _),) = idx.doc_to_leaves[i]
        if (head.branch_summary[branch, m] > 0) != (i < m):
            raise ArithmeticError((dim, i))
    order = head.branch_summary[:, m].argsort(descending=True)
    for buf in head.buffers():
        if buf.shape[0] == 2:
            buf.copy_(buf[order])
    head.requires_grad_(False).eval()
    attn = head.token_cross_attn
    if attn is None:
        raise TypeError("Expected token attention")
    attn.w_q.weight.zero_()
    attn.geo_val_gate.fill_(0.5)
    return head, torch.from_numpy(idx.doc_keys_np).reshape(2, m, dim)


def directions(
    head: ContentAddressedTextTreeModule, bits: torch.Tensor
) -> torch.Tensor:
    batch, _, m = bits.shape
    tokens = torch.zeros(batch, 3, m + 2)
    tokens[:, 0, -1] = 1
    tokens[:, 1, m] = 0.8
    tokens[:, 2, m] = -0.8
    tokens[:, 1:, :m] = 0.6 * bits / math.sqrt(m)
    mask = torch.ones(batch, 3, dtype=torch.bool)
    return head.compute_branch_queries_and_root_logits(tokens[:, 0], tokens, mask)[1]


def scores(q: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bsd,snd->bsn", q, keys)


def gap(logits: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    positive = logits.masked_fill(bits < 0, torch.inf).flatten(1).amin(1)
    negative = logits.masked_fill(bits > 0, -torch.inf).flatten(1).amax(1)
    return positive - negative


def requests(dim: int) -> torch.Tensor:
    n = 2 * (dim - 2)
    k = dim // 2 + 1
    rng = np.random.default_rng(2026)
    if dim == 12:
        indices = np.array(list(combinations(range(n), k)))
        rng.shuffle(indices)
    else:
        indices = np.stack([rng.choice(n, k, replace=False) for _ in range(256)])
    values = -torch.ones(len(indices), n)
    values.scatter_(1, torch.from_numpy(indices), 1)
    return values.reshape(len(values), 2, dim - 2)


def train(
    tree: tuple[ContentAddressedTextTreeModule, torch.Tensor],
    bits: torch.Tensor,
    seed: int,
) -> None:
    head, keys = tree
    torch.manual_seed(seed)
    m = bits.shape[-1]
    perm = torch.randperm(m)
    sign = torch.randint(0, 2, (m,)).float() * 2 - 1
    inputs = bits[:, :, perm] * sign
    decoder = nn.Linear(m, m, bias=False)
    opt = torch.optim.AdamW(decoder.parameters(), lr=0.02, weight_decay=0.001)
    for _ in range(10):
        for ix in torch.randperm(4096).split(128):
            prediction = scores(directions(head, decoder(inputs[ix])), keys)
            loss = nn.functional.softplus(
                -100 * (prediction - 0.64 / math.sqrt(5)) * bits[ix]
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        q = torch.cat([directions(head, decoder(x)) for x in inputs[4096:].split(512)])
        truth = bits[4096:]
        flat = normalize(q.mean(1, keepdim=True), dim=-1).expand_as(q)
        arms = {}
        result = {
            "seed": seed,
            "train": 4096,
            "heldout": len(q),
            "permutation": perm.tolist(),
            "sign": sign.tolist(),
            "decoder": decoder.weight.tolist(),
            "arms": arms,
        }
        for name, values in (("tree", q), ("flat", flat), ("swapped", q.flip(1))):
            margins = gap(scores(values, keys), truth)
            arms[name] = {
                "strict": int((margins > 0).sum()),
                "margin": float(margins.min()),
            }
        torch.save((truth, q, keys), OUT / f"heldout-{seed}.pt")
        (OUT / f"learned-{seed}.json").write_text(json.dumps(result, allow_nan=False))
        print("LEARNED", seed, arms)


def main() -> None:
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    for dim in (12, 768, 1024):
        head, keys = geometry(dim)
        bits = requests(dim)
        q = torch.cat([directions(head, x) for x in bits.split(512)])
        margins = gap(scores(q, keys), bits)
        bound = 0.143 / math.sqrt(dim - 2)
        if not (margins > bound).all():
            raise ArithmeticError(dim)
        record = {
            "dimension": dim,
            "k": dim // 2 + 1,
            "docs": keys.shape[0] * keys.shape[1],
            "requests": len(bits),
            "strict": int((margins > 0).sum()),
            "gap": float(margins.min()),
            "bound": bound,
        }
        torch.save((bits, q, keys), OUT / f"family-{dim}.pt")
        (OUT / f"family-{dim}.json").write_text(json.dumps(record))
        print("PROOF", record, flush=True)
        if dim == 12:
            for seed in (42, 43, 44):
                train((head, keys), bits, seed)
    print("DONE_FAMILY")


if __name__ == "__main__":
    main()
