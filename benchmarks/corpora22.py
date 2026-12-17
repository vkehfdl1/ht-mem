import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

from benchmarks.run_track21 import Corpus, Qrels, load
from ht_mem import TopKLoRAEncoder, balanced_spherical_kmeans
from ht_mem.block_head import BlockKeys

TARGETS: Final = {
    "scidocs": (
        "acebceec772628c6679d76d6cff30ad517d17f4e",
        "735ea1048e37b1ebce14c6dc3d33a5edaf66d3dc",
    ),
    "arguana": (
        "9bcf8fc0320c4e3860e25b8b85fa205fcdd7078f",
        "ae5468c6f1c198109a8af5f0d4dc58bd18b6fea7",
    ),
}


def target(name: str) -> Corpus:
    if name == "nfcorpus":
        return load(name)
    revision, judgments = TARGETS[name]

    def texts(split: str) -> dict[str, str]:
        path = hf_hub_download(
            f"BeIR/{name}",
            f"{split}/{split}-00000-of-00001.parquet",
            repo_type="dataset",
            revision=revision,
        )
        return {
            str(r["_id"]): f"{r['title'] or ''} {r['text']}".strip()
            for r in pq.read_table(path).to_pylist()
        }

    path = hf_hub_download(
        f"BeIR/{name}-qrels", "test.tsv", repo_type="dataset", revision=judgments
    )
    test: Qrels = {}
    with Path(path).open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if int(row["score"]) > 0:
                test.setdefault(row["query-id"], {})[row["corpus-id"]] = int(
                    row["score"]
                )
    return Corpus(texts("corpus"), texts("queries"), {}, test, 0)


def encode(encoder: TopKLoRAEncoder, texts: list[str]) -> torch.Tensor:
    return torch.cat(
        [
            encoder.forward_texts_frozen(texts[i : i + 32]).cpu()
            for i in range(0, len(texts), 32)
        ]
    )


@dataclass(frozen=True, slots=True)
class Domain:
    name: str
    data: Corpus
    keys: torch.Tensor
    flat: BlockKeys
    blocks: BlockKeys
    queries: torch.Tensor
    doc_ids: list[str]
    qids: list[str]

    @classmethod
    def build(cls, name: str, data: Corpus, encoder: TopKLoRAEncoder) -> "Domain":
        keys = encoder.encode_documents(
            list(data.documents.values()), max_len=256, batch_size=32
        )
        labels, _ = balanced_spherical_kmeans(keys.numpy(), n_clusters=32, seed=42)
        qids = sorted(data.test)
        return cls(
            name,
            data,
            keys,
            BlockKeys(keys, torch.zeros(len(keys), dtype=torch.long)),
            BlockKeys(keys, torch.from_numpy(labels).long()),
            encode(encoder, [data.queries[q] for q in qids]),
            list(data.documents),
            qids,
        )
