from dataclasses import dataclass


@dataclass
class HTMemConfig:
    depth: int = 2
    n_branches: int = 24
    max_leaf_docs: int = 48
    root_overlap_ratio: float = 0.93
    n_prototypes: int = 6
    seed: int = 42
    device: str = "auto"

    backbone_name: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    top_k_layers: int = 3
    lora_rank: int = 12
    lora_alpha: float = 24.0
    lora_dropout: float = 0.08
    include_ffn_lora: bool = False
    root_hidden: int = 96
    use_token_attn: bool = True
    use_leaf_token_routing: bool = True
    use_leaf_token_attn: bool = True
    use_dynamic_proto: bool = True
    attn_dim: int = 96
    attn_heads: int = 4
    tok_proj_rank: int = 48
    pos_loss_mode: str = "hybrid"
    n_hard_neg: int = 6
    n_rand_neg: int = 58
    n_intra_leaf_negs: int = 0
    max_query_len: int = 128
