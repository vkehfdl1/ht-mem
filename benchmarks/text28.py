import json
import sys
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.functional import normalize

from benchmarks.family28 import model_for
from benchmarks.prepare28 import OUT, ROOT
from ht_mem import ContentAddressedTextTreeModule, HTMemConfig, HTMemEngine
from ht_mem.neural_modules import build_content_mask


def partition(keys: np.ndarray) -> tuple[HTMemEngine, torch.Tensor]:
    engine = HTMemEngine(
        HTMemConfig(
            device="cpu",
            n_branches=256,
            n_prototypes=1,
            partitioner="balanced_kmeans",
            root_overlap_mode="none",
            free_slot_leaf_fill=False,
            head_type="cross_attn",
            use_leaf_token_routing=False,
            use_leaf_token_attn=False,
        )
    ).fit_index(keys)
    mapping = engine.index.doc_to_leaves
    if not all(len(mapping[i]) == 1 for i in range(len(keys))):
        raise ValueError("Each row must occur once")
    return engine, torch.tensor([mapping[i][0][0] for i in range(len(keys))])


@dataclass(frozen=True, slots=True)
class Data:
    keys: torch.Tensor
    tokens: torch.Tensor
    cls: torch.Tensor
    mask: torch.Tensor
    grades: torch.Tensor
    owner: torch.Tensor
    engine: HTMemEngine

    def route(
        self, head: ContentAddressedTextTreeModule, ix: torch.Tensor
    ) -> torch.Tensor:
        return head.compute_branch_queries_and_root_logits(
            self.cls[ix], self.tokens[ix], self.mask[ix]
        )[1]

    def fit(self, seed: int, tied: bool) -> ContentAddressedTextTreeModule:
        torch.manual_seed(seed)
        head = model_for(self.engine)
        opt = torch.optim.AdamW(head.parameters(), lr=0.0003, weight_decay=0.015)
        rng = np.random.default_rng(seed)
        for _ in range(12):
            for indices in np.array_split(rng.permutation(30), 5):
                ix = torch.from_numpy(indices)
                ids = torch.from_numpy(
                    np.stack(
                        [
                            np.stack(
                                [
                                    rng.choice(np.flatnonzero(mask.numpy()), 64)
                                    for mask in (
                                        self.grades[j] > 0,
                                        self.grades[j] == 0,
                                    )
                                ]
                            )
                            for j in indices
                        ]
                    )
                )
                q = self.route(head, ix)
                if tied:
                    q = normalize(q.mean(1, keepdim=True), dim=2).expand_as(q)
                vectors = q[torch.arange(len(ix))[:, None, None], self.owner[ids]]
                scores = (vectors * self.keys[ids]).sum(-1)
                loss = torch.nn.functional.softplus(
                    20 * (scores[:, 1] - scores[:, 0])
                ).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return head.eval()

    def score(self, vectors: torch.Tensor) -> torch.Tensor:
        if vectors.ndim == 2:
            return vectors @ self.keys.T
        result = torch.empty((len(vectors), len(self.keys)))
        for b in range(vectors.shape[1]):
            ids = torch.where(self.owner == b)[0]
            result[:, ids] = vectors[:, b] @ self.keys[ids].T
        return result


def metrics(scores: torch.Tensor, grades: torch.Tensor) -> list[dict[str, float | int]]:
    discount = 1 / np.log2(np.arange(2, 12))
    result = []
    for s, g in zip(scores.numpy(), grades.numpy(), strict=True):
        if not np.isfinite(s).all():
            raise ArithmeticError("Invalid prediction")
        docs = np.argsort(-s, kind="stable")[:10]
        ideal = np.sort(g)[::-1][:10]
        pos = g > 0
        gap = float(s[pos].min() - s[~pos].max())
        judged_gap = float(s[pos].min() - s[g == 0].max())
        result.append(
            {
                "ndcg": float((np.maximum(g[docs], 0) @ discount) / (ideal @ discount)),
                "recall": float(pos[docs].sum() / pos.sum()),
                "gap": gap,
                "judged_gap": judged_gap,
                "exact": int(gap > 0),
            }
        )
    return result


def main(dim: int) -> None:
    keys, tokens, cls, mask, prefix = torch.load(
        ROOT / f"encoded-{dim}.pt", weights_only=True
    )
    grades = torch.from_numpy(np.load(OUT / f"grades-{dim}.npy"))
    engine, owner = partition(keys.numpy())
    data = Data(
        keys, tokens, cls, build_content_mask(mask, prefix), grades, owner, engine
    )
    test = torch.arange(30, 50)
    for seed in (42, 43, 44):
        separate = data.fit(seed, False)
        shared = data.fit(seed, True)
        with torch.no_grad():
            q = data.route(separate, test)
            arms = {
                "frozen": data.score(cls[test]),
                "tree": data.score(q),
                "collapsed": data.score(normalize(q.mean(1))),
                "permuted": data.score(q.roll(1, dims=1)),
                "flat_trained": data.score(normalize(data.route(shared, test).mean(1))),
            }
            results = {k: metrics(v, grades[test]) for k, v in arms.items()}
        stem = f"text-{dim}-{seed}"
        torch.save(arms, OUT / f"{stem}.pt")
        (OUT / f"{stem}.json").write_text(json.dumps(results, allow_nan=False))
        print("TEXT", stem, {k: sum(r["exact"] for r in v) for k, v in results.items()})
    print("DONE_TEXT", dim)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(int(sys.argv[1]))
