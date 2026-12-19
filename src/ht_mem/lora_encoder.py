import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

GEMMA2_MODEL_NAME = "google/embeddinggemma-2"
GEMMA2_QUERY_PREFIX = "task: search result | query: "
GEMMA2_DOC_PREFIX = "title: none | text: "
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
QWEN3_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
QWEN3_QUERY_PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"


def _is_embeddinggemma2(cfg, model_name: str) -> bool:
    mtype = str(getattr(cfg, "model_type", "")).lower()
    if "embeddinggemma2" in mtype:
        return True
    return "embeddinggemma-2" in model_name.lower()


def _is_qwen3(cfg, model_name: str) -> bool:
    mtype = str(getattr(cfg, "model_type", "")).lower()
    if mtype == "qwen3":
        return True
    return "qwen3" in model_name.lower()


def resolve_query_prefix(
    model_name: str,
    query_prefix: str = "auto",
    is_gemma2: bool = False,
    is_qwen3: bool = False,
) -> str:
    if query_prefix != "auto":
        return query_prefix
    if is_gemma2 or "embeddinggemma-2" in model_name.lower():
        return GEMMA2_QUERY_PREFIX
    if is_qwen3 or "qwen3" in model_name.lower():
        return QWEN3_QUERY_PREFIX
    if "bge" in model_name.lower():
        return BGE_QUERY_PREFIX
    return ""


def resolve_backbone_dtype(device: torch.device, is_gemma2: bool, requested: str = "auto") -> torch.dtype:
    req = str(requested).lower()
    if req in ("fp16", "float16"):
        if is_gemma2:
            raise ValueError("float16 is unsupported for EmbeddingGemma-2 due to activation outliers; use bfloat16 or float32")
        return torch.float16
    if req in ("fp32", "float32"):
        return torch.float32
    if req in ("bf16", "bfloat16"):
        if is_gemma2 and device.type == "cpu":
            return torch.float32
        return torch.bfloat16
    if req != "auto":
        raise ValueError(f"Unknown backbone_dtype: {requested}")
    if not is_gemma2:
        return torch.float32
    if device.type == "mps":
        return torch.bfloat16
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float32
    return torch.float32


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 12, alpha: float = 24.0, dropout: float = 0.08):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / float(rank)
        self.lora_enabled = True
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.lora_enabled:
            return out
        if x.dtype != self.lora_a.dtype:
            x_cast = self.dropout(x.to(self.lora_a.dtype))
            delta = F.linear(F.linear(x_cast, self.lora_a), self.lora_b)
            return (out.to(self.lora_a.dtype) + self.scale * delta).to(out.dtype)
        delta = F.linear(F.linear(self.dropout(x), self.lora_a), self.lora_b)
        return out + self.scale * delta

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        w = self.base.weight.detach().float()
        delta = self.lora_b.detach().float() @ self.lora_a.detach().float()
        return (w + self.scale * delta).to(dtype=self.base.weight.dtype).cpu().contiguous()


class TopKLoRAEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_prefix: str = "auto",
        top_k_layers: int = 3,
        rank: int = 12,
        alpha: float = 24.0,
        dropout: float = 0.08,
        include_ffn: bool = False,
        backbone_dtype: str = "auto",
        text_only: bool = True,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.text_only = bool(text_only)
        self.device = device or torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            cfg = AutoConfig.from_pretrained(model_name, local_files_only=True)
            local_only = True
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            cfg = AutoConfig.from_pretrained(model_name)
            local_only = False

        self.is_gemma2 = _is_embeddinggemma2(cfg, model_name)
        self.is_qwen3 = (not self.is_gemma2) and _is_qwen3(cfg, model_name)
        self.needs_input_ids = self.is_gemma2
        self.query_prefix = resolve_query_prefix(
            model_name,
            query_prefix=query_prefix,
            is_gemma2=self.is_gemma2,
            is_qwen3=self.is_qwen3,
        )
        self.base_dtype = resolve_backbone_dtype(
            self.device,
            self.is_gemma2 or self.is_qwen3,
            requested=backbone_dtype,
        )
        if self.is_qwen3:
            self.tokenizer.padding_side = "right"

        if self.is_gemma2:
            if self.text_only:
                cfg.vision_config = None
                cfg.audio_config = None
            full_model = AutoModel.from_pretrained(
                model_name,
                config=cfg,
                dtype=self.base_dtype,
                local_files_only=local_only,
            )
            if self.text_only and hasattr(full_model, "language_model"):
                self.full_model = None
                self.backbone = full_model.language_model
                del full_model
            else:
                self.full_model = full_model
                self.backbone = getattr(full_model, "language_model", full_model)

            self.backbone.eval()
            if self.full_model is not None:
                self.full_model.eval()
                for p in self.full_model.parameters():
                    p.requires_grad = False
            for p in self.backbone.parameters():
                p.requires_grad = False

            tcfg = self.backbone.config
            self.num_layers = int(tcfg.num_hidden_layers)
            self.hidden_size = int(tcfg.hidden_size)
            self.ple_dim = int(tcfg.hidden_size_per_layer_input)
            self.output_dim = int(tcfg.embedding_dim)
            self.top_k_layers = max(0, min(int(top_k_layers), self.num_layers))
            self.start_layer = self.num_layers - self.top_k_layers

            for li in range(self.start_layer, self.num_layers):
                layer = self.backbone.layers[li]
                attn = layer.self_attn
                attn.q_proj = LoRALinear(attn.q_proj, rank=rank, alpha=alpha, dropout=dropout)
                attn.k_proj = LoRALinear(attn.k_proj, rank=rank, alpha=alpha, dropout=dropout)
                attn.v_proj = LoRALinear(attn.v_proj, rank=rank, alpha=alpha, dropout=dropout)
                attn.o_proj = LoRALinear(attn.o_proj, rank=rank, alpha=alpha, dropout=dropout)
                if include_ffn:
                    ffn_r = max(4, rank // 2)
                    layer.mlp.gate_proj = LoRALinear(layer.mlp.gate_proj, rank=ffn_r, alpha=alpha * 0.5, dropout=dropout)
                    layer.mlp.up_proj = LoRALinear(layer.mlp.up_proj, rank=ffn_r, alpha=alpha * 0.5, dropout=dropout)
                    layer.mlp.down_proj = LoRALinear(layer.mlp.down_proj, rank=ffn_r, alpha=alpha * 0.5, dropout=dropout)

            clean_prefix = self.query_prefix.rstrip()
            self.prefix_tokens = (
                max(0, len(self.tokenizer.encode(clean_prefix, add_special_tokens=False))) if clean_prefix else 0
            )
            if self.full_model is not None:
                self.full_model.to(device=self.device, dtype=self.base_dtype)
            else:
                self.backbone.to(device=self.device, dtype=self.base_dtype)
            for m in self.modules():
                if isinstance(m, LoRALinear):
                    m.lora_a.data = m.lora_a.data.to(device=self.device, dtype=torch.float32)
                    m.lora_b.data = m.lora_b.data.to(device=self.device, dtype=torch.float32)
        elif self.is_qwen3:
            self.full_model = None
            self.backbone = AutoModel.from_pretrained(
                model_name,
                config=cfg,
                dtype=self.base_dtype,
                local_files_only=local_only,
            )
            self.backbone.eval()
            for p in self.backbone.parameters():
                p.requires_grad = False

            tcfg = self.backbone.config
            self.num_layers = int(tcfg.num_hidden_layers)
            self.hidden_size = int(tcfg.hidden_size)
            self.ple_dim = 0
            self.output_dim = self.hidden_size
            self.top_k_layers = max(0, min(int(top_k_layers), self.num_layers))
            self.start_layer = self.num_layers - self.top_k_layers

            for li in range(self.start_layer, self.num_layers):
                layer = self.backbone.layers[li]
                attn = layer.self_attn
                attn.q_proj = LoRALinear(attn.q_proj, rank=rank, alpha=alpha, dropout=dropout)
                attn.k_proj = LoRALinear(attn.k_proj, rank=rank, alpha=alpha, dropout=dropout)
                attn.v_proj = LoRALinear(attn.v_proj, rank=rank, alpha=alpha, dropout=dropout)
                attn.o_proj = LoRALinear(attn.o_proj, rank=rank, alpha=alpha, dropout=dropout)
                if include_ffn:
                    ffn_r = max(4, rank // 2)
                    layer.mlp.gate_proj = LoRALinear(layer.mlp.gate_proj, rank=ffn_r, alpha=alpha * 0.5, dropout=dropout)
                    layer.mlp.up_proj = LoRALinear(layer.mlp.up_proj, rank=ffn_r, alpha=alpha * 0.5, dropout=dropout)
                    layer.mlp.down_proj = LoRALinear(layer.mlp.down_proj, rank=ffn_r, alpha=alpha * 0.5, dropout=dropout)

            pref_ids = self.tokenizer.encode(self.query_prefix, add_special_tokens=False) if self.query_prefix else []
            self.prefix_tokens = max(0, len(pref_ids) - 1)
            self.backbone.to(device=self.device, dtype=self.base_dtype)
            for m in self.modules():
                if isinstance(m, LoRALinear):
                    m.lora_a.data = m.lora_a.data.to(device=self.device, dtype=torch.float32)
                    m.lora_b.data = m.lora_b.data.to(device=self.device, dtype=torch.float32)
        else:
            self.full_model = None
            self.backbone = AutoModel.from_pretrained(model_name, local_files_only=local_only)
            self.backbone.eval()
            for p in self.backbone.parameters():
                p.requires_grad = False

            self.num_layers = int(self.backbone.config.num_hidden_layers)
            self.hidden_size = int(self.backbone.config.hidden_size)
            self.ple_dim = 0
            self.output_dim = self.hidden_size
            self.top_k_layers = max(0, min(int(top_k_layers), self.num_layers))
            self.start_layer = self.num_layers - self.top_k_layers

            for li in range(self.start_layer, self.num_layers):
                layer = self.backbone.encoder.layer[li]
                layer.attention.self.query = LoRALinear(layer.attention.self.query, rank=rank, alpha=alpha, dropout=dropout)
                layer.attention.self.key = LoRALinear(layer.attention.self.key, rank=rank, alpha=alpha, dropout=dropout)
                layer.attention.self.value = LoRALinear(layer.attention.self.value, rank=rank, alpha=alpha, dropout=dropout)
                layer.attention.output.dense = LoRALinear(
                    layer.attention.output.dense, rank=rank, alpha=alpha, dropout=dropout
                )
                if include_ffn:
                    ffn_r = max(4, rank // 2)
                    layer.intermediate.dense = LoRALinear(
                        layer.intermediate.dense, rank=ffn_r, alpha=alpha * 0.5, dropout=dropout
                    )
                    layer.output.dense = LoRALinear(layer.output.dense, rank=ffn_r, alpha=alpha * 0.5, dropout=dropout)

            self.prefix_tokens = (
                max(0, len(self.tokenizer.encode(self.query_prefix, add_special_tokens=False)))
                if self.query_prefix
                else 0
            )
            self.to(self.device)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_all_lora(self):
        for p in self.parameters():
            p.requires_grad = False
        self.set_lora_train_mode(False)

    def set_lora_train_mode(self, training: bool):
        self.backbone.eval()
        for m in self.modules():
            if isinstance(m, LoRALinear):
                m.train(training)

    def _build_ext_mask(self, attention_mask: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        if hasattr(self.backbone, "_create_attention_masks"):
            import inspect

            sig = inspect.signature(self.backbone._create_attention_masks)
            kwargs: dict = {
                "attention_mask": attention_mask,
                "encoder_attention_mask": None,
                "embedding_output": hidden,
                "encoder_hidden_states": None,
            }
            if "past_key_values" in sig.parameters:
                kwargs["past_key_values"] = None
            if "cache" in sig.parameters:
                kwargs["cache"] = None
            if "position_ids" in sig.parameters:
                kwargs["position_ids"] = None
            ext_mask, _ = self.backbone._create_attention_masks(**kwargs)
            return ext_mask
        return self.backbone.get_extended_attention_mask(attention_mask, attention_mask.shape)

    def _run_bert_layer(self, layer: nn.Module, h: torch.Tensor, ext_mask: torch.Tensor) -> torch.Tensor:
        out = layer(h, ext_mask)
        return out[0] if isinstance(out, tuple) else out

    def _build_gemma2_masks_and_rope(
        self,
        hidden_like: torch.Tensor,
        raw_mask: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
        from transformers.masking_utils import (
            create_bidirectional_mask,
            create_bidirectional_sliding_window_mask,
        )

        seq_len = hidden_like.shape[1]
        position_ids = torch.arange(seq_len, device=hidden_like.device).unsqueeze(0)
        mask_kwargs = {
            "config": self.backbone.config,
            "inputs_embeds": hidden_like,
            "attention_mask": raw_mask,
        }
        attn_masks = {
            "full_attention": create_bidirectional_mask(**mask_kwargs),
            "sliding_attention": create_bidirectional_sliding_window_mask(**mask_kwargs),
        }
        pos_embs = {
            lt: self.backbone.rotary_emb(hidden_like, position_ids, lt) for lt in self.backbone.unique_layer_types
        }
        return attn_masks, pos_embs

    @torch.no_grad()
    def _compute_ple_top(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        if self.top_k_layers <= 0:
            return None
        inputs_embeds = self.backbone.embed_tokens(input_ids)
        ple_mod = self.backbone.ple
        row_start = self.start_layer * self.ple_dim
        row_end = self.num_layers * self.ple_dim
        w_slice = ple_mod.per_layer_model_projection.weight[row_start:row_end]
        proj = F.linear(inputs_embeds, w_slice) * ple_mod.per_layer_model_projection_scale
        proj = proj.reshape(*inputs_embeds.shape[:-1], self.top_k_layers, self.ple_dim)
        return ple_mod.per_layer_projection_norm(proj)

    @staticmethod
    def _pool_and_normalize_gemma2(h_proj: torch.Tensor, raw_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_f = h_proj.float()
        m_f = raw_mask.to(dtype=torch.float32).unsqueeze(-1)
        pooled = (h_f * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1e-9)
        pooled_norm = F.normalize(pooled, p=2, dim=-1)
        h_tok_unit = F.normalize(h_f, p=2, dim=-1)
        return h_tok_unit, pooled_norm

    def _build_qwen3_masks_and_rope(
        self,
        hidden_like: torch.Tensor,
        raw_mask: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        import inspect
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

        seq_len = hidden_like.shape[1]
        cache_position = torch.arange(seq_len, device=hidden_like.device)
        position_ids = cache_position.unsqueeze(0)
        sig_params = inspect.signature(create_causal_mask).parameters
        mask_kwargs: dict = {
            "config": self.backbone.config,
            "attention_mask": raw_mask,
            "position_ids": position_ids,
        }
        if "inputs_embeds" in sig_params:
            mask_kwargs["inputs_embeds"] = hidden_like
        else:
            mask_kwargs["input_embeds"] = hidden_like
        if "cache_position" in sig_params:
            mask_kwargs["cache_position"] = cache_position
        if "past_key_values" in sig_params:
            mask_kwargs["past_key_values"] = None
        elif "cache" in sig_params:
            mask_kwargs["cache"] = None
        causal_masks = {"full_attention": create_causal_mask(**mask_kwargs)}
        if getattr(self.backbone, "has_sliding_layers", False):
            causal_masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        pos_embs = self.backbone.rotary_emb(hidden_like, position_ids)
        return causal_masks, pos_embs, position_ids

    @staticmethod
    def _pool_and_normalize_qwen3(h_normed: torch.Tensor, raw_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_f = h_normed.float()
        last_idx = raw_mask.sum(dim=1).long().clamp(min=1) - 1
        pooled = h_f[torch.arange(h_f.shape[0], device=h_f.device), last_idx]
        pooled_norm = F.normalize(pooled, p=2, dim=-1)
        h_tok_unit = F.normalize(h_f, p=2, dim=-1)
        return h_tok_unit, pooled_norm

    @torch.no_grad()
    def precompute_prefix_states(
        self,
        queries: list[str],
        max_len: int = 128,
        batch_size: int = 32,
        return_input_ids: bool = False,
    ) -> tuple:
        was_training = any(m.training for m in self.modules() if isinstance(m, LoRALinear))
        self.set_lora_train_mode(False)
        prefixed = [self.query_prefix + q for q in queries]
        enc = self.tokenizer(prefixed, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        n = len(queries)
        seq_len = int(enc["input_ids"].shape[1])
        mask_all = enc["attention_mask"].clone()
        ids_all = enc["input_ids"].to(dtype=torch.int32).clone()

        if self.is_gemma2:
            h_pre_all = torch.empty((n, seq_len, self.hidden_size), dtype=self.base_dtype)
            pooled_all = torch.empty((n, self.output_dim), dtype=torch.float32)
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                ids_b = enc["input_ids"][start:end].to(self.device)
                mask_b = enc["attention_mask"][start:end].to(self.device)
                inputs_embeds = self.backbone.embed_tokens(ids_b)
                ple_all = self.backbone.ple(inputs_embeds)
                attn_masks, pos_embs = self._build_gemma2_masks_and_rope(inputs_embeds, mask_b)
                h = inputs_embeds
                for li in range(self.start_layer):
                    lt = self.backbone.config.layer_types[li]
                    h = self.backbone.layers[li](
                        h,
                        ple_all[:, :, li, :],
                        attention_mask=attn_masks[lt],
                        position_embeddings=pos_embs[lt],
                    )
                h_pre_all[start:end] = h.cpu()
                h_top = h
                for li in range(self.start_layer, self.num_layers):
                    lt = self.backbone.config.layer_types[li]
                    h_top = self.backbone.layers[li](
                        h_top,
                        ple_all[:, :, li, :],
                        attention_mask=attn_masks[lt],
                        position_embeddings=pos_embs[lt],
                    )
                h_proj = self.backbone.embedding_projection(self.backbone.norm(h_top))
                _, pooled_norm = self._pool_and_normalize_gemma2(h_proj, mask_b)
                pooled_all[start:end] = pooled_norm.cpu()
            self.set_lora_train_mode(was_training)
            if return_input_ids:
                return h_pre_all, ids_all, mask_all, pooled_all
            return h_pre_all, mask_all, pooled_all

        if self.is_qwen3:
            h_pre_all = torch.empty((n, seq_len, self.hidden_size), dtype=self.base_dtype)
            pooled_all = torch.empty((n, self.output_dim), dtype=torch.float32)
            layer_types = getattr(self.backbone.config, "layer_types", None)
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                ids_b = enc["input_ids"][start:end].to(self.device)
                mask_b = enc["attention_mask"][start:end].to(self.device)
                h = self.backbone.embed_tokens(ids_b)
                causal_masks, pos_embs, pos_ids = self._build_qwen3_masks_and_rope(h, mask_b)
                for li in range(self.start_layer):
                    lt = layer_types[li] if layer_types is not None else "full_attention"
                    h = self.backbone.layers[li](
                        h,
                        attention_mask=causal_masks[lt],
                        position_embeddings=pos_embs,
                        position_ids=pos_ids,
                    )
                h_pre_all[start:end] = h.cpu()
                h_top = h
                for li in range(self.start_layer, self.num_layers):
                    lt = layer_types[li] if layer_types is not None else "full_attention"
                    h_top = self.backbone.layers[li](
                        h_top,
                        attention_mask=causal_masks[lt],
                        position_embeddings=pos_embs,
                        position_ids=pos_ids,
                    )
                _, pooled_norm = self._pool_and_normalize_qwen3(self.backbone.norm(h_top), mask_b)
                pooled_all[start:end] = pooled_norm.cpu()
            self.set_lora_train_mode(was_training)
            if return_input_ids:
                return h_pre_all, ids_all, mask_all, pooled_all
            return h_pre_all, mask_all, pooled_all

        h_pre_all = torch.empty((n, seq_len, self.hidden_size), dtype=torch.float32)
        cls_all = torch.empty((n, self.output_dim), dtype=torch.float32)
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            ids_b = enc["input_ids"][start:end].to(self.device)
            mask_b = enc["attention_mask"][start:end].to(self.device)
            tt = enc.get("token_type_ids")
            tt_b = tt[start:end].to(self.device) if tt is not None else None
            emb_out = self.backbone.embeddings(input_ids=ids_b, token_type_ids=tt_b)
            ext_mask = self._build_ext_mask(mask_b, emb_out)
            h = emb_out
            for li in range(self.start_layer):
                h = self._run_bert_layer(self.backbone.encoder.layer[li], h, ext_mask)
            h_pre_all[start:end] = h.cpu()
            h_top = h
            for li in range(self.start_layer, self.num_layers):
                h_top = self._run_bert_layer(self.backbone.encoder.layer[li], h_top, ext_mask)
            cls_all[start:end] = F.normalize(h_top[:, 0], p=2, dim=-1).cpu()

        self.set_lora_train_mode(was_training)
        if return_input_ids:
            return h_pre_all, ids_all, mask_all, cls_all
        return h_pre_all, mask_all, cls_all

    def forward_from_prefix(
        self,
        h_pre: torch.Tensor,
        raw_mask: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.is_gemma2:
            if input_ids is None:
                raise ValueError("input_ids is required for EmbeddingGemma-2 forward_from_prefix")
            h = h_pre.to(device=self.device, dtype=self.base_dtype)
            ids_long = input_ids.to(device=self.device, dtype=torch.long)
            mask_dev = raw_mask.to(device=self.device)
            ple_top = self._compute_ple_top(ids_long)
            attn_masks, pos_embs = self._build_gemma2_masks_and_rope(h, mask_dev)
            for idx, li in enumerate(range(self.start_layer, self.num_layers)):
                lt = self.backbone.config.layer_types[li]
                h = self.backbone.layers[li](
                    h,
                    ple_top[:, :, idx, :],
                    attention_mask=attn_masks[lt],
                    position_embeddings=pos_embs[lt],
                )
            h_proj = self.backbone.embedding_projection(self.backbone.norm(h))
            return self._pool_and_normalize_gemma2(h_proj, mask_dev)

        if self.is_qwen3:
            h = h_pre.to(device=self.device, dtype=self.base_dtype)
            mask_dev = raw_mask.to(device=self.device)
            causal_masks, pos_embs, pos_ids = self._build_qwen3_masks_and_rope(h, mask_dev)
            layer_types = getattr(self.backbone.config, "layer_types", None)
            for li in range(self.start_layer, self.num_layers):
                lt = layer_types[li] if layer_types is not None else "full_attention"
                h = self.backbone.layers[li](
                    h,
                    attention_mask=causal_masks[lt],
                    position_embeddings=pos_embs,
                    position_ids=pos_ids,
                )
            return self._pool_and_normalize_qwen3(self.backbone.norm(h), mask_dev)

        ext_mask = self._build_ext_mask(raw_mask, h_pre)
        h = h_pre
        for li in range(self.start_layer, self.num_layers):
            h = self._run_bert_layer(self.backbone.encoder.layer[li], h, ext_mask)
        return h, F.normalize(h[:, 0], p=2, dim=-1)

    def forward_texts(self, queries: list[str], max_len: int = 128) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prefixed = [self.query_prefix + q for q in queries]
        enc = self.tokenizer(prefixed, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        if self.is_gemma2:
            ids_dev = enc["input_ids"].to(self.device)
            mask_dev = enc["attention_mask"].to(self.device)
            out = self.backbone(input_ids=ids_dev, attention_mask=mask_dev)
            h_tok_unit, pooled_norm = self._pool_and_normalize_gemma2(out.last_hidden_state, mask_dev)
            return h_tok_unit, pooled_norm, mask_dev

        if self.is_qwen3:
            ids_dev = enc["input_ids"].to(self.device)
            mask_dev = enc["attention_mask"].to(self.device)
            out = self.backbone(input_ids=ids_dev, attention_mask=mask_dev)
            h_tok_unit, pooled_norm = self._pool_and_normalize_qwen3(out.last_hidden_state, mask_dev)
            return h_tok_unit, pooled_norm, mask_dev

        enc_dev = {k: v.to(self.device) for k, v in enc.items()}
        out = self.backbone(**enc_dev)
        h = out.last_hidden_state
        return h, F.normalize(h[:, 0], p=2, dim=-1), enc_dev["attention_mask"]

    @torch.no_grad()
    def forward_texts_frozen(self, queries: list[str], max_len: int = 128) -> torch.Tensor:
        lora_mods = [m for m in self.modules() if isinstance(m, LoRALinear)]
        prev_flags = [m.lora_enabled for m in lora_mods]
        try:
            for m in lora_mods:
                m.lora_enabled = False
            _, cls_norm, _ = self.forward_texts(queries, max_len=max_len)
            return cls_norm
        finally:
            for m, flag in zip(lora_mods, prev_flags):
                m.lora_enabled = flag

    @torch.no_grad()
    def encode_documents(
        self,
        doc_texts: list[str],
        max_len: int = 512,
        batch_size: int = 16,
    ) -> torch.Tensor:
        was_training = any(m.training for m in self.modules() if isinstance(m, LoRALinear))
        self.set_lora_train_mode(False)
        n = len(doc_texts)
        if n == 0:
            return torch.empty((0, self.output_dim), dtype=torch.float32)
        eff_bs = min(batch_size, 16) if self.is_gemma2 else batch_size
        formatted = [GEMMA2_DOC_PREFIX + t for t in doc_texts] if self.is_gemma2 else doc_texts
        order = sorted(range(n), key=lambda i: len(formatted[i]))
        out_all = torch.empty((n, self.output_dim), dtype=torch.float32)
        for start in range(0, n, eff_bs):
            end = min(n, start + eff_bs)
            idxs = order[start:end]
            batch_txt = [formatted[i] for i in idxs]
            enc = self.tokenizer(batch_txt, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            if self.is_gemma2:
                ids_dev = enc["input_ids"].to(self.device)
                mask_dev = enc["attention_mask"].to(self.device)
                res = self.backbone(input_ids=ids_dev, attention_mask=mask_dev)
                _, pooled_norm = self._pool_and_normalize_gemma2(res.last_hidden_state, mask_dev)
                out_all[idxs] = pooled_norm.cpu()
            elif self.is_qwen3:
                ids_dev = enc["input_ids"].to(self.device)
                mask_dev = enc["attention_mask"].to(self.device)
                res = self.backbone(input_ids=ids_dev, attention_mask=mask_dev)
                _, pooled_norm = self._pool_and_normalize_qwen3(res.last_hidden_state, mask_dev)
                out_all[idxs] = pooled_norm.cpu()
            else:
                enc_dev = {k: v.to(self.device) for k, v in enc.items()}
                res = self.backbone(**enc_dev)
                out_all[idxs] = F.normalize(res.last_hidden_state[:, 0], p=2, dim=-1).cpu()
        self.set_lora_train_mode(was_training)
        return out_all

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if "lora_" in k}

    def load_lora_state_dict(self, state: dict[str, torch.Tensor]):
        cur = self.state_dict()
        for k, v in state.items():
            if k in cur:
                cur[k].copy_(v.to(device=cur[k].device, dtype=cur[k].dtype))

    @torch.no_grad()
    def merged_backbone_state_dict(self) -> dict[str, torch.Tensor]:
        lora_prefixes: dict[str, LoRALinear] = {}
        for name, mod in self.backbone.named_modules():
            if isinstance(mod, LoRALinear):
                lora_prefixes[name] = mod

        merged: dict[str, torch.Tensor] = {}
        seen_ptrs: set[int] = set()
        raw_sd = self.backbone.state_dict()

        for key, tensor in raw_sd.items():
            matched_prefix = None
            for prefix in lora_prefixes:
                if key.startswith(prefix + "."):
                    matched_prefix = prefix
                    break
            if matched_prefix is not None:
                suffix = key[len(matched_prefix) + 1 :]
                if suffix == "base.weight":
                    out_t = lora_prefixes[matched_prefix].merged_weight()
                    out_key = f"{matched_prefix}.weight"
                elif suffix == "base.bias":
                    out_t = tensor.detach().cpu().contiguous()
                    out_key = f"{matched_prefix}.bias"
                else:
                    continue
            else:
                out_t = tensor.detach().cpu().contiguous()
                out_key = key

            ptr = int(out_t.data_ptr())
            if ptr in seen_ptrs:
                out_t = out_t.clone()
            seen_ptrs.add(int(out_t.data_ptr()))
            merged[out_key] = out_t

        return merged

    def export_merged_safetensors(self, out_dir: str) -> dict:
        os.makedirs(out_dir, exist_ok=True)
        merged_sd = self.merged_backbone_state_dict()
        save_safetensors_file(merged_sd, os.path.join(out_dir, "model.safetensors"))
        self.backbone.config.save_pretrained(out_dir)
        self.tokenizer.save_pretrained(out_dir)
        arch = str(getattr(self.backbone.config, "model_type", "bert")).lower()
        pooling = "mean" if self.is_gemma2 else ("last_token" if self.is_qwen3 else "cls")
        return {
            "backbone_name": str(self.model_name),
            "architecture": arch,
            "pooling": pooling,
            "normalize_tokens": bool(self.is_gemma2 or self.is_qwen3),
            "query_prefix": str(self.query_prefix),
            "prefix_tokens": int(self.prefix_tokens),
            "dim": int(self.output_dim),
            "lora_merged": True,
        }
