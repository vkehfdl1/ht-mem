# Reconstructing the external inputs

The original scripts import two modules from outside the repository. This adapter
implements their data contracts. It does not recover the authors' original splits,
document templates or embedding files. In particular, the HippoCamp snapshot gives
1,497 documents and HERB product JSON is rendered here with product/type headers.
Compare systems within this run. Do not treat those metrics as Track 19 replicas.

Set `MULTIHOP_DATA_DIR` to the directory containing `corpus.json`,
`train_1000.json`, `test_300.json` from the LTR MultiHop export (document IDs in
corpus order, `doc_0000` etc.). Set `HERB_DATA_DIR` to the LTR HERB export
containing `raw/products/*.json` and `data/{train_products22,test_products8}.json`.
These exports are not shipped. The loader also reads `HTMEM_HF_HUB_DIR`
(default `~/.cache/huggingface/hub`): cache HippoCamp viewer Parquet, BEIR FiQA
and FiQA qrels, LegalBench-RAG, BGE-small-en-v1.5, KURE-Sparse-nano with pooling
config and EmbeddingGemma-2. Use a clean cache with one complete snapshot per ID.

From the root, use the Track 21 environment for BGE, validation and replay.
Point `EG_PYTHON` at a separate Python with the project dependencies and
Transformers 5.27.0 for the four sparse suites. The recorded replay used an
existing Track 18 BGE cache for MultiHop and FiQA after five alignment probes;
`--exp-cache` accepts that directory. An empty directory forces fresh encoding
when starting with an empty `DATA`. Do not reuse `DATA` across different inputs.

```sh
export DATA="$(mktemp -d)"
export PYTHONPATH="$PWD/src:$PWD/benchmarks:$DATA"
export HTMEM_LEGACY_DATA_ROOT="$DATA"
python -m legacy22.prepare --data-root "$DATA"
python benchmarks/run_v4_benchmark.py --data-root "$DATA" --mode all
python benchmarks/verify_e2e_bundle_parity.py --data-root "$DATA" --rust-bin "$CLI" --out "$DATA/bundle.json"
for suite in multihop herb fiqa legalbench; do
  "$EG_PYTHON" -m legacy22.prepare --data-root "$DATA" --suites "parity_$suite"
done
python -m legacy22.validate --data-root "$DATA"
python benchmarks/verify_rust_vs_python.py --bench-root "$DATA" --rust-bin "$CLI" --out-json "$DATA/parity.json"
```

`CLI` is the absolute path to the release `ht-mem` binary with Candle. Validation
checks alignment dimensions, ID resolution, unit norms and split overlap, and marks
any missing sparse suite explicitly. It cannot guarantee the original text order
from shape or the alignment probes alone. The Rust parity reference uses these
same inputs on both sides.
