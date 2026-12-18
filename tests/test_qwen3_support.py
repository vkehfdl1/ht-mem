import json
import os
import tempfile
import lancedb
import numpy as np
import pyarrow as pa
from ht_mem.lora_encoder import QWEN3_QUERY_PREFIX, _is_qwen3, resolve_query_prefix
from ht_mem.train_lancedb import _load_lancedb, _match_training_jsonl, _resolve_minsync_identity


def test_qwen3_detection_and_prefix():
    class DummyCfg:
        model_type = "qwen3"

    assert _is_qwen3(DummyCfg(), "custom-model")
    assert _is_qwen3(object(), "Qwen/Qwen3-Embedding-0.6B")
    assert resolve_query_prefix("Qwen/Qwen3-Embedding-0.6B", "auto", is_qwen3=True) == QWEN3_QUERY_PREFIX
    assert resolve_query_prefix("Qwen/Qwen3-Embedding-0.6B", "custom: ", is_qwen3=True) == "custom: "


def test_train_lancedb_identity_and_matching():
    with tempfile.TemporaryDirectory() as td:
        store_dir = os.path.join(td, "store")
        with open(os.path.join(td, "autorag-embedding-identity.json"), "w", encoding="utf-8") as f:
            json.dump({"model": "Qwen/Qwen3-Embedding-0.6B", "queryPrefix": QWEN3_QUERY_PREFIX}, f)

        model_id, prefix = _resolve_minsync_identity(td, "auto", "auto")
        assert model_id == "Qwen/Qwen3-Embedding-0.6B"
        assert prefix == QWEN3_QUERY_PREFIX

        rng = np.random.default_rng(7)
        vecs = rng.standard_normal((4, 8)).astype(np.float32)
        db = lancedb.connect(store_dir)
        tbl_data = pa.table(
            {
                "id": ["c0", "c1", "c2", "c3"],
                "path": ["files/docs/a.md", "files/docs/b.md", "files/docs/c.md", "files/docs/d.md"],
                "text": [
                    "budget approval for Q3 marketing campaign is 50M KRW",
                    "quarterly engineering roadmap and hiring plan",
                    "NIPA open-source AI grant budget breakdown",
                    "conference banner design assets and schedule",
                ],
                "vector": pa.FixedSizeListArray.from_arrays(pa.array(vecs.ravel(), type=pa.float32()), 8),
            }
        )
        db.create_table("documents", tbl_data)

        chunk_ids, display_paths, raw_paths, texts, doc_embs, doc_sp = _load_lancedb(store_dir, td)
        assert chunk_ids == ["c0", "c1", "c2", "c3"]
        assert doc_embs.shape == (4, 8)
        assert doc_sp is None

        jsonl_path = os.path.join(td, "train.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"query": "Q3 budget?", "positives": ["c0"]}) + "\n")
            f.write(
                json.dumps(
                    {
                        "query": "NIPA grant budget?",
                        "positive_evidence": [
                            {"source": "docs/c.md", "excerpt": "NIPA open-source AI grant budget breakdown"}
                        ],
                    }
                )
                + "\n"
            )

        q_texts, pos_lists = _match_training_jsonl(jsonl_path, chunk_ids, display_paths, raw_paths, texts)
        assert len(q_texts) == 2
        assert pos_lists == [[0], [2]]
