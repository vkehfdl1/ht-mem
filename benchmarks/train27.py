import hashlib
import json
import sys
from enum import Enum
from time import perf_counter
from typing import assert_never

import numpy as np
import torch
from scipy import sparse

from benchmarks.prepare27 import BGE, OUT, ROOT, SEEDS
from ht_mem import HTMemConfig, HTMemEngine, MultiViewTreeHead, TopKLoRAEncoder
from ht_mem.engine import _mine_frozen_hard_negatives


class Source(str, Enum):
    LEAF = "leaf"
    RANDOM = "random"
    HARD = "hard"


class Experiment(HTMemEngine):
    def __init__(self, config: HTMemConfig, source: Source):
        super().__init__(config)
        self.source = source
        self.draw = np.random.default_rng(config.seed + 27000)
        self.shared = hashlib.sha256()
        self.selected = hashlib.sha256()
        self.counts: list[tuple[int, int, int, int]] = []
        self.initial = ""
        self.extra_pool: list[list[int]] = []

    def prepare_hard(self, texts: list[str], labels: list[list[int]]) -> None:
        encoder = TopKLoRAEncoder(model_name=str(BGE), device=self.device)
        _, _, queries = encoder.precompute_prefix_states(texts)
        keys = self.index.doc_keys_np
        if keys is None:
            raise ValueError("Missing keys")
        pools = _mine_frozen_hard_negatives(
            queries.numpy(), keys, labels, top_k=64 + max(map(len, labels))
        )
        self.extra_pool = [pool[:64] for pool in pools]

    def _sample_intra_leaf_negs_for_pos(
        self,
        pos_list: list[int],
        pos_set: set[int],
        n_negs: int,
        rng: np.random.Generator,
        max_leaves: int = 4,
    ) -> list[int]:
        if not self.counts:
            if self.text_model is None or self.lora_encoder is None:
                raise RuntimeError("Missing model")
            initial = hashlib.sha256()
            params = self.lora_encoder.trainable_parameters() + list(
                self.text_model.parameters()
            )
            for param in params:
                initial.update(param.detach().numpy().tobytes())
            self.initial = initial.hexdigest()
        self.shared.update(json.dumps([pos_list, sorted(pos_set)]).encode())
        return super()._sample_intra_leaf_negs_for_pos(
            pos_list, pos_set, n_negs, rng, max_leaves
        )

    def _poly_negatives(
        self,
        query_index: int,
        positives: set[int],
        siblings: list[int],
        background: list[int],
        hard_pool: list[int],
    ) -> list[int]:
        reference = super()._poly_negatives(
            query_index, positives, siblings, background, hard_pool
        )
        common = set(background)
        slots = [j for j, d in enumerate(siblings) if d not in common]
        chosen = siblings.copy()
        excluded = positives | common
        match self.source:
            case Source.LEAF:
                pass
            case Source.RANDOM:
                for j in slots:
                    d = int(self.draw.integers(self.index.n_docs))
                    while d in excluded:
                        d = int(self.draw.integers(self.index.n_docs))
                    chosen[j] = d
                    excluded.add(d)
            case Source.HARD:
                pool = sorted(set(self.extra_pool[query_index]) - excluded)
                for j, d in zip(
                    slots,
                    self.draw.choice(pool, len(slots), replace=False),
                    strict=True,
                ):
                    chosen[j] = int(d)
            case unreachable:
                assert_never(unreachable)
        result = super()._poly_negatives(
            query_index, positives, chosen, background, hard_pool
        )
        if (
            len(result) != len(reference)
            or set(result) & positives
            or not common.issubset(result)
        ):
            raise ArithmeticError("Negative controls diverged")
        self.shared.update(json.dumps([siblings, background, hard_pool]).encode())
        self.selected.update(json.dumps(result).encode())
        self.counts.append(
            (
                len(result),
                len(slots),
                len(set(siblings) - set(result)),
                len((set(result) - common) & set(hard_pool)),
            )
        )
        return result


def train(seed: int, joint: bool) -> None:
    stage = "joint" if joint else "dense"
    cfg = HTMemConfig(
        backbone_name=str(BGE),
        seed=seed,
        device="cpu",
        n_branches=28,
        emeans_backend="torch_cpu",
        sparse_scalpel_mode="local_idf_lift",
        sparse_local_idf_gamma=0.5,
    )
    texts, labels, _ = json.loads((ROOT / "queries.json").read_text())
    with np.load(ROOT / "dense.npz") as inputs:
        keys = inputs["doc_embs"]
    doc_sp = sparse.load_npz(ROOT / "doc.npz") if joint else None
    query_sp = sparse.load_npz(ROOT / "fit.npz") if joint else None
    index = HTMemEngine(cfg).fit_index(keys, doc_sp).index
    if index.leaf_doc_ids_np is None:
        raise ValueError("Missing tree")
    tree = hashlib.sha256(index.leaf_doc_ids_np.tobytes()).hexdigest()
    print("INDEX", stage, seed, index.root_partitioner_used, tree, flush=True)
    for source in Source:
        name = f"{seed}-{stage}-{source.value}"
        record = OUT / f"{name}-fit.json"
        if record.exists() and (ROOT / f"{name}.pt").exists():
            continue
        model = Experiment(cfg, source)
        model.index = index
        start = perf_counter()
        if source == Source.HARD:
            model.prepare_hard(texts, labels)
        model.fit_text_e2e(texts, labels, train_q_sparse=query_sp, epochs=12)
        elapsed = perf_counter() - start
        if (
            not isinstance(model.text_model, MultiViewTreeHead)
            or model.lora_encoder is None
            or len(model.counts) != 12 * len(texts)
            or model.fit_info["use_dual"] != joint
        ):
            raise RuntimeError(name)
        model.save(str(ROOT / f"{name}.pt"))
        params = model.lora_encoder.count_trainable_params() + sum(
            p.numel() for p in model.text_model.parameters() if p.requires_grad
        )
        counts = np.array(model.counts)
        info = {
            "name": name,
            "tree": tree,
            "partitioner": index.root_partitioner_used,
            "params": params,
            "init": model.initial,
            "shared_draws": model.shared.hexdigest(),
            "selected_draws": model.selected.hexdigest(),
            "presentations": len(counts),
            "unique_counts": hashlib.sha256(counts[:, :2].tobytes()).hexdigest(),
            "negatives": counts[:, 0].mean(),
            "slots": counts[:, 1].mean(),
            "swaps": counts[:, 2].mean(),
            "in_top64": counts[:, 3].mean(),
            "seconds": elapsed,
        }
        record.write_text(json.dumps(info, indent=2, allow_nan=False))
        print("FIT", name, params, round(elapsed, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    for trial in map(int, sys.argv[2:]):
        if trial not in SEEDS or sys.argv[1] not in ("dense", "joint"):
            raise ValueError(sys.argv)
        train(trial, sys.argv[1] == "joint")
    print("DONE_TRAIN", sys.argv[1:])
