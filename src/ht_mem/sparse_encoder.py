import glob
import json
import os
import numpy as np
from scipy import sparse
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer


def _resolve_snapshot_or_id(model_id: str) -> str:
    hub_folder = "models--" + model_id.replace("/", "--")
    pattern = os.path.expanduser(f"~/.cache/huggingface/hub/{hub_folder}/snapshots/*")
    matches = sorted(glob.glob(pattern))
    return matches[-1] if matches else model_id


class SpladeEncoder:
    def __init__(self, model_name: str = "nlpai-lab/KURE-Sparse-nano", device: str | None = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.source_dir = _resolve_snapshot_or_id(model_name)
        is_local = os.path.isdir(self.source_dir)

        pool_cfg_path = os.path.join(self.source_dir, "1_ShiftedTopKSpladePooling", "config.json")
        if is_local and os.path.exists(pool_cfg_path):
            self.pool_cfg = json.load(open(pool_cfg_path))
            self.logit_shift = float(self.pool_cfg.get("logit_shift", 0.0))
            self.prefix_token_ids = [int(t) for t in (self.pool_cfg.get("prefix_token_ids") or [])]
            self.masked_vocab_ids = [int(t) for t in (self.pool_cfg.get("masked_vocab_ids") or [])]
            self.canonical_ids = self.pool_cfg.get("canonical_ids")
            self.doc_prefix = "[D] "
            self.query_prefix = "[Q] "
            self.vocab_dim = int(self.pool_cfg.get("embedding_dimension", 36282))
            dtype = torch.bfloat16 if self.device == "mps" else torch.float32
        else:
            self.pool_cfg = {}
            self.logit_shift = 0.0
            self.prefix_token_ids = []
            self.masked_vocab_ids = []
            self.canonical_ids = None
            self.doc_prefix = ""
            self.query_prefix = ""
            self.vocab_dim = 0
            dtype = torch.float16 if self.device == "mps" else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(self.source_dir, local_files_only=is_local)
        self.model = AutoModelForMaskedLM.from_pretrained(
            self.source_dir,
            local_files_only=is_local,
            dtype=dtype,
        ).to(self.device).eval()

        if self.vocab_dim == 0:
            self.vocab_dim = int(self.model.config.vocab_size)

        self.canon_t = (
            torch.tensor(self.canonical_ids, dtype=torch.long, device=self.device)
            if self.canonical_ids is not None
            else None
        )
        self.masked_vocab_t = (
            torch.tensor(self.masked_vocab_ids, dtype=torch.long, device=self.device)
            if self.masked_vocab_ids
            else None
        )

    @torch.no_grad()
    def encode_to_csr(
        self,
        texts: list[str],
        is_query: bool = False,
        max_length: int = 256,
        batch_size: int = 64,
        top_k: int | None = 512,
        min_val: float = 0.01,
    ) -> sparse.csr_matrix:
        n = len(texts)
        if n == 0:
            return sparse.csr_matrix((0, self.vocab_dim), dtype=np.float32)

        prefix = self.query_prefix if is_query else self.doc_prefix
        prefixed = [prefix + t for t in texts]
        order = sorted(range(n), key=lambda i: len(prefixed[i]))

        row_cols: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(n)]
        row_vals: list[np.ndarray] = [np.empty(0, dtype=np.float32) for _ in range(n)]

        pos = 0
        while pos < n:
            cur_len_chars = len(prefixed[order[pos]])
            eff_bs = batch_size
            if cur_len_chars > 900:
                eff_bs = min(batch_size, 32)
            if cur_len_chars > 1800:
                eff_bs = min(batch_size, 16)
            batch_ids = order[pos : pos + eff_bs]
            pos += eff_bs
            batch_txt = [prefixed[i] for i in batch_ids]

            enc = self.tokenizer(
                batch_txt,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits.float()
            mask = enc["attention_mask"].clone()
            for tid in self.prefix_token_ids:
                mask = mask.masked_fill(enc["input_ids"] == tid, 0)

            bsz, seq_len, vocab_sz = logits.shape
            pooled = torch.zeros((bsz, vocab_sz), dtype=torch.float32, device=self.device)
            for c0 in range(0, seq_len, 128):
                x = logits[:, c0 : c0 + 128, :]
                if self.logit_shift != 0.0:
                    x = x - self.logit_shift
                if self.masked_vocab_t is not None:
                    x = x.index_fill(-1, self.masked_vocab_t, 0.0)
                m_slice = mask[:, c0 : c0 + 128].unsqueeze(-1).float()
                x = (x * m_slice).relu().log1p()
                pooled = torch.maximum(pooled, x.max(dim=1).values)

            if self.canon_t is not None:
                canon = self.canon_t.unsqueeze(0).expand_as(pooled)
                folded = pooled.new_zeros((bsz, self.vocab_dim))
                pooled = folded.scatter_reduce(-1, canon, pooled, reduce="amax", include_self=False)

            if top_k is not None and top_k < self.vocab_dim:
                tv, ti = torch.topk(pooled, k=top_k, dim=-1)
                tv_np = tv.cpu().numpy()
                ti_np = ti.cpu().numpy()
                for bi, orig_idx in enumerate(batch_ids):
                    keep = tv_np[bi] > min_val
                    cols = ti_np[bi][keep].astype(np.int32)
                    vals = tv_np[bi][keep].astype(np.float32)
                    if len(cols) > 1:
                        s_ord = np.argsort(cols)
                        cols = cols[s_ord]
                        vals = vals[s_ord]
                    row_cols[orig_idx] = cols
                    row_vals[orig_idx] = vals
            else:
                p_np = pooled.cpu().numpy()
                for bi, orig_idx in enumerate(batch_ids):
                    row = p_np[bi]
                    cols = np.flatnonzero(row > min_val).astype(np.int32)
                    vals = row[cols].astype(np.float32)
                    row_cols[orig_idx] = cols
                    row_vals[orig_idx] = vals

        indptr = np.zeros(n + 1, dtype=np.int64)
        for i in range(n):
            indptr[i + 1] = indptr[i] + len(row_cols[i])
        indices = np.concatenate(row_cols) if indptr[-1] > 0 else np.empty(0, dtype=np.int32)
        data = np.concatenate(row_vals) if indptr[-1] > 0 else np.empty(0, dtype=np.float32)
        return sparse.csr_matrix((data, indices, indptr), shape=(n, self.vocab_dim), dtype=np.float32)
