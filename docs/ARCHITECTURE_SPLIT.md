# HT-MEM v4.2 Split Architecture: Train in Python, Serve & Run Everywhere in Rust Crates

> **Core Principle**: Keep PyTorch strictly inside the offline **Training Plane** (`src/ht_mem`), freeze the trained model into a self-contained portable **`.htmem/` Bundle** (with Top-K LoRA algebraically merged into standard HuggingFace `safetensors`), and run 100% of production indexing, retrieval, online updates, and raw-text query serving in **Pure-Rust Crates** (`crates/`) with **zero Python runtime dependency**.

---

## 1. End-to-End System Topology

```mermaid
flowchart LR
    subgraph PY["Offline Training Plane (Python: ht_mem)"]
        TR["HTMemEngine.fit_index() + fit_text_e2e()"]
        MRG["LoRALinear.merged_weight(): W + (alpha/r) B@A"]
        EXP["engine.export_bundle('corpus.htmem', doc_ids=...)"]
        TR --> MRG --> EXP
    end

    subgraph BUNDLE["Portable Artifact (.htmem/ Directory)"]
        MAN["manifest.json (schema v1, mode, beams, encoder meta)"]
        IDX["index.htmm (PackedHtMemIndex + SPLADE CSR + O(1) TextTreeModelWeights)"]
        IDS["doc_ids.json (internal i32 -> external String doc_id)"]
        ENC["query_encoder/ (merged model.safetensors + config.json + tokenizer.json)"]
    end

    subgraph RS["Production Serving & Embedded Plane (Rust Cargo Workspace)"]
        CORE["ht-mem-core (SIMD NEON/AVX2, gemm, e-means, SPLADE scalpels, O(1) neural tree)"]
        FAC["ht-mem (HtMemBundle, HtMemRuntime, DenseQueryEncoder & SparseQueryEncoder traits)"]
        CANDLE["ht-mem-candle (CandleBertEncoder: CPU / Accelerate / Metal / CUDA)"]
        EXT["Custom Encoder Impl (im-not-llm / inl, HTTP, gRPC, ONNX)"]
        CLI["ht-mem-cli (build, query, inspect, search-bundle, --jsonl stdio server)"]
        CORE --> FAC
        FAC --> CANDLE --> CLI
        FAC --> EXT
    end

    EXP --> BUNDLE --> FAC
```

---

## 2. Crate & Package Responsibility Matrix

| Layer | Package / Crate | ML Runtime Deps | Owns |
|---|---|---|---|
| **Training Plane** | Python `ht_mem` (`src/ht_mem/`) | PyTorch, Transformers, `safetensors`, optional `faiss` | Offline Top-K LoRA + `$O(1)` `TextE2E-O1` + Dual Modality Gate training, zero-query / few-shot self-training, `engine.export_bundle(...)`. |
| **Core Engine** | Rust `ht-mem-core` (`crates/ht-mem-core`) | **None** | Auto-tiered `e-means` (`BalEmeans-SoftBand`), `PackedHtMemIndex`, SPLADE leaf scalpels, dynamic branch creation, `$O(1)` neural tree forward pass, ARM64 NEON / x86 AVX2 SIMD + `gemm`, binary `HTMM` I/O. |
| **App Facade & Traits** | Rust `ht-mem` (`crates/ht-mem`) | **None** | `HtMemEngine`, `HtMemBuilder`, `.htmem/` `HtMemBundle` (external `String` doc IDs + incremental `add_document_with_id`), pluggable `DenseQueryEncoder` & `SparseQueryEncoder` traits, `HtMemRuntime<D, S>`. |
| **Local Pure-Rust Encoder** | Rust `ht-mem-candle` (`crates/ht-mem-candle`) | `candle-core`, `candle-nn`, `tokenizers` | Optional zero-Python local `CandleBertEncoder` loading Python's merged `query_encoder/model.safetensors` with fused QKV GEMM on CPU / Apple Accelerate / Apple Metal / CUDA. |
| **Deployment Binary** | Rust `ht-mem-cli` (`crates/ht-mem-cli`) | Optional `ht-mem-candle` (`default`) | Single binary `ht-mem`: `build`, `query`, `inspect` (both `.htmm` and `.htmem/`), and `search-bundle` (`--query`, `--queries-file`, `--jsonl` stdio daemon). |

---

## 3. Portable `.htmem/` Bundle Contract (`schema_version = 1`)

Calling `engine.export_bundle("my_corpus.htmem", doc_ids=doc_ids)` in Python writes a self-contained directory (takes `~0.13s` for `bge-small`):

```text
my_corpus.htmem/
├── manifest.json          # Format, version, mode, beams, index dimensions, encoder config
├── index.htmm             # Binary HTMM v1 snapshot (tree + sparse CSR + O(1) neural weights)
├── doc_ids.json           # JSON array mapping internal i32 slot ID -> external String doc_id
└── query_encoder/         # Optional: standard HF directory with LoRA weights algebraically merged
    ├── config.json
    ├── model.safetensors  # Zero LoRA overhead at inference: W_merged = W_base + (alpha/rank) * B @ A
    ├── tokenizer.json
    └── tokenizer_config.json
```

### Why Algebraically Merging LoRA Matters
- During Python training, `LoRALinear` keeps frozen base weights separate from trainable `lora_a` / `lora_b` (`rank=12`) so per-corpus checkpoints stay tiny (`~1.5 MB`).
- At bundle export time, `TopKLoRAEncoder.export_merged_safetensors()` computes `W_merged = W_base + (alpha / rank) * (B @ A)` in `fp32` without mutating the live PyTorch model and writes standard HuggingFace `model.safetensors`.
- Every standard inference runtime (`ht-mem-candle`, `im-not-llm`/`inl`, ONNX Runtime, vLLM/TEI, etc.) loads the exported encoder with **zero custom LoRA kernels** and **zero extra inference FLOPs**.

---

## 4. Integration Patterns for Rust Applications

### Pattern A: Zero-Python All-in-One Local Serving (`ht-mem` + `ht-mem-candle`)
```rust
use ht_mem_candle::{open_bundle_runtime, CandleDeviceKind};

let rt = open_bundle_runtime("my_corpus.htmem", CandleDeviceKind::Auto)?;
let out = rt.search_text("Which clause governs indemnification caps?", 10)?;
for hit in out.hits {
    println!("{} (score={:.4})", hit.doc_id, hit.score);
}
```

### Pattern B: Plugging an External Embedding Stack (e.g., `im-not-llm` / `inl`, HTTP, ONNX)
`ht-mem` has **zero ML framework dependencies**. Any service can implement `DenseQueryEncoder` (and optionally `SparseQueryEncoder`) in ~15 lines:

```rust
use ht_mem::{DenseQueryEncoder, EncodedQuery, HtMemBundle, HtMemRuntime, Result};

struct ExternalEmbedder { /* HTTP / inl / ONNX client */ }

impl DenseQueryEncoder for ExternalEmbedder {
    fn dim(&self) -> usize { 384 }
    fn encode_query(&self, query: &str) -> Result<EncodedQuery> {
        let cls_norm: Vec<f32> = todo!();
        Ok(EncodedQuery::dense_only(cls_norm))
    }
}

let bundle = HtMemBundle::load("my_corpus.htmem")?;
let rt = HtMemRuntime::new(bundle, ExternalEmbedder {})?;
let out = rt.search_text("quarterly revenue forecast", 10)?;
```

### Pattern C: Language-Agnostic Stdio JSONL Serving (`ht-mem-cli`)
```bash
# Build with Apple Accelerate + Metal (macOS) or default CPU / --features cuda (Linux)
cargo build -p ht-mem-cli --release --features accelerate,metal

# Single raw-text query (zero Python)
ht-mem search-bundle --bundle my_corpus.htmem --query "Who acquired the studio?" --device auto

# Long-lived JSONL streaming daemon over stdin/stdout (for Electron, Node, Bun, Go, etc.)
echo '{"query": "Who acquired the studio?", "top_k": 10}' \
  | ht-mem search-bundle --bundle my_corpus.htmem --jsonl --device auto
```

---

## 5. Verified End-to-End Raw-Text Parity & Latency (`MultiHop-RAG`, `265` Queries)

Trained `BAAI/bge-small-en-v1.5` `TextE2E-O1` (`388.7K` trainable params, `8` epochs, `LEAKAGE=0`) in Python -> exported via `engine.export_bundle(...)` (`0.128s`) -> evaluated all `265` real raw-text test queries in Pure Rust (`ht-mem search-bundle`, zero Python) on Apple M4 Max ([raw JSON](./results/e2e_bundle_parity_and_bench.json)):

| Runtime / Backend | Batch Size | Exact Top-10 Doc ID Match | `max |score_py - score_rs|` | `|Δ nDCG@10|` | `|Δ AllGold@10|` | Mean Latency | QPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Python PyTorch CPU (`1t`) | `1` | reference | `0.0` | `0.000000` | `0.000000` | `8.60 ms/q` | `116.3` |
| Python PyTorch MPS | `1` | reference | `0.0` | `0.000000` | `0.000000` | `16.25 ms/q` | `61.5` |
| **Pure-Rust `ht-mem-candle` Metal (`1t`)** | `1` | **100.0% (`265/265`)** | **`4.50e-07`** | **`0.000000`** | **`0.000000`** | **`4.997 ms/q`** (**`3.25×` vs MPS, `1.72×` vs CPU**) | **`200.1`** |
| **Pure-Rust `ht-mem-candle` CPU (`1t`)** | `1` | **100.0% (`265/265`)** | **`4.79e-07`** | **`0.000000`** | **`0.000000`** | `12.08 ms/q` | `82.8` |
| **Pure-Rust `ht-mem-candle` Metal (`8t`)** | `32` | **100.0% (`265/265`)** | **`4.73e-07`** | **`0.000000`** | **`0.000000`** | **`3.23 ms/q`** | **`309.4`** |
| **Pure-Rust `ht-mem-candle` CPU (`8t`)** | `32` | **100.0% (`265/265`)** | **`6.30e-07`** | **`0.000000`** | **`0.000000`** | `5.68 ms/q` | `176.2` |
| **Pure-Rust `ht-mem-cli --jsonl` stdio** | `1` | **100.0% (`5/5`)** | — | **`0.000000`** | **`0.000000`** | — | streaming |

*(Evaluated metrics identical across Python and all Rust backends: `nDCG@10 = 0.8409`, `MRR@10 = 0.9080`, `Recall@10 = 0.9154`, `AllGold@10 = 0.8113`, `Active = 45.18%`.)*
