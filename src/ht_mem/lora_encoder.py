import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 12, alpha: float = 24.0, dropout: float = 0.08):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.dropout(x), self.lora_a), self.lora_b)
        return out + self.scale * delta


class TopKLoRAEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_prefix: str = "Represent this sentence for searching relevant passages: ",
        top_k_layers: int = 3,
        rank: int = 12,
        alpha: float = 24.0,
        dropout: float = 0.08,
        include_ffn: bool = False,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.device = device or torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self.backbone = AutoModel.from_pretrained(model_name, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.backbone = AutoModel.from_pretrained(model_name)

        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.num_layers = int(self.backbone.config.num_hidden_layers)
        self.hidden_size = int(self.backbone.config.hidden_size)
        self.top_k_layers = min(top_k_layers, self.num_layers)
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

        self.prefix_tokens = max(0, len(self.tokenizer.encode(query_prefix, add_special_tokens=False))) if query_prefix else 0
        self.to(self.device)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_lora_train_mode(self, training: bool):
        self.backbone.eval()
        for m in self.modules():
            if isinstance(m, LoRALinear):
                m.train(training)

    def _build_ext_mask(self, attention_mask: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        if hasattr(self.backbone, "_create_attention_masks"):
            ext_mask, _ = self.backbone._create_attention_masks(
                attention_mask=attention_mask,
                encoder_attention_mask=None,
                embedding_output=hidden,
                encoder_hidden_states=None,
                cache=None,
                position_ids=None,
            )
            return ext_mask
        return self.backbone.get_extended_attention_mask(attention_mask, attention_mask.shape)

    def _run_layer(self, layer: nn.Module, h: torch.Tensor, ext_mask: torch.Tensor) -> torch.Tensor:
        out = layer(h, ext_mask)
        return out[0] if isinstance(out, tuple) else out

    @torch.no_grad()
    def precompute_prefix_states(
        self,
        queries: list[str],
        max_len: int = 128,
        batch_size: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        was_training = any(m.training for m in self.modules() if isinstance(m, LoRALinear))
        self.backbone.eval()
        prefixed = [self.query_prefix + q for q in queries]
        enc = self.tokenizer(prefixed, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        n = len(queries)
        seq_len = int(enc["input_ids"].shape[1])
        h_pre_all = torch.empty((n, seq_len, self.hidden_size), dtype=torch.float32)
        mask_all = enc["attention_mask"].clone()
        cls_all = torch.empty((n, self.hidden_size), dtype=torch.float32)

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
                h = self._run_layer(self.backbone.encoder.layer[li], h, ext_mask)
            h_pre_all[start:end] = h.cpu()
            h_top = h
            for li in range(self.start_layer, self.num_layers):
                h_top = self._run_layer(self.backbone.encoder.layer[li], h_top, ext_mask)
            cls_all[start:end] = F.normalize(h_top[:, 0], p=2, dim=-1).cpu()

        self.set_lora_train_mode(was_training)
        return h_pre_all, mask_all, cls_all

    def forward_from_prefix(self, h_pre: torch.Tensor, raw_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ext_mask = self._build_ext_mask(raw_mask, h_pre)
        h = h_pre
        for li in range(self.start_layer, self.num_layers):
            h = self._run_layer(self.backbone.encoder.layer[li], h, ext_mask)
        return h, F.normalize(h[:, 0], p=2, dim=-1)

    def forward_texts(self, queries: list[str], max_len: int = 128) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prefixed = [self.query_prefix + q for q in queries]
        enc = self.tokenizer(prefixed, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc_dev = {k: v.to(self.device) for k, v in enc.items()}
        out = self.backbone(**enc_dev)
        h = out.last_hidden_state
        return h, F.normalize(h[:, 0], p=2, dim=-1), enc_dev["attention_mask"]

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if "lora_" in k}

    def load_lora_state_dict(self, state: dict[str, torch.Tensor]):
        cur = self.state_dict()
        for k, v in state.items():
            if k in cur:
                cur[k].copy_(v.to(self.device))
