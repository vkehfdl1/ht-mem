from dataclasses import dataclass


@dataclass
class HTMemConfig:
    depth: int = 2
    n_branches: int = 0
    max_leaf_docs: int = 32
    balanced: bool = True
    partitioner: str = "auto"
    emeans_min_n: int = 4096
    emeans_strict_min_n: int = 100000
    emeans_nepochs: float = 5.0
    emeans_batch_law: str = "throughput"
    emeans_u: float = 0.005
    emeans_lower_factor: float = 0.70
    emeans_upper_factor: float = 1.35
    emeans_backend: str = "auto"
    emeans_cuda_graphs: bool = False
    target_fill: float = 0.80
    min_fill: float = 0.30
    bias_margin_scale: float = 0.45
    root_overlap_mode: str = "margin"
    target_root_overlap: float = 1.20
    root_overlap_ratio: float = 0.93
    free_slot_leaf_fill: bool = True
    free_slot_tau_leaf: float | None = None
    cold_branch_center_alpha: float = 0.0
    n_prototypes: int = 6
    enable_dynamic_branches: bool = True
    stage_novel_docs: bool = True
    dynamic_novel_quantile: float = 0.20
    dynamic_min_branch_docs: int = 0
    dynamic_target_branch_size: int = 1100
    seed: int = 42
    device: str = "auto"

    backbone_name: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "auto"
    backbone_dtype: str = "auto"
    text_only: bool = True
    index_batch_size: int = 16
    top_k_layers: int = 3
    lora_rank: int = 12
    lora_alpha: float = 24.0
    lora_dropout: float = 0.08
    include_ffn_lora: bool = False
    saturation_val_threshold: float = 0.95

    head_type: str = "polytree"
    n_poly_views: int = 32
    poly_attn_dim: int = 128
    poly_attn_heads: int = 4
    poly_out_max_norm: float = 0.85
    poly_delta_max_norm: float = 0.65
    poly_intra_leaf_negs: int = 8
    poly_pure_nce: bool = True
    poly_route_bonus: float = 0.0
    poly_use_route_cls_blend: bool = False

    root_hidden: int = 96
    use_token_attn: bool = True
    use_leaf_token_routing: bool = True
    use_dynamic_proto: bool = True
    zero_gate_init: bool = False
    own_leaf_neg_scoring: bool = False
    attn_dim: int = 96
    attn_heads: int = 4
    tok_proj_rank: int = 48
    sal_hidden: int = 48
    attn_dropout: float | None = None
    attn_max_norm: float = 0.55
    attn_out_max_norm: float = 0.85
    attn_delta_reg: float = 0.0
    attn_weight_decay: float | None = None
    route_loss_weight: float = 0.65
    leaf_loss_weight: float = 0.50
    pos_loss_mode: str = "hybrid"
    n_hard_neg: int = 6
    n_rand_neg: int = 58
    n_intra_leaf_negs: int = 0
    max_query_len: int = 128

    sparse_scalpel_mode: str = "none"
    sparse_local_idf_gamma: float = 0.0
    use_sparse_branch_rescue: bool = True
    use_sparse_leaf_rescue: bool = False
    sparse_branch_proto_mode: str = "mean"
    sparse_branch_topk: int = 512
    sparse_leaf_topk: int = 192
    use_adaptive_modality_gate: bool = True
    gate_hidden: int = 24
    gate_dropout: float = 0.15
    gate_warmup_epochs: int = 1
    cold_alpha_route: float = 0.25
    cold_alpha_score: float = 0.35
