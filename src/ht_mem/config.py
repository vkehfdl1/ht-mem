from dataclasses import dataclass


@dataclass
class HTMemConfig:
    depth: int = 2
    n_branches: int = 24
    max_leaf_docs: int = 48
    root_overlap_ratio: float = 0.93
    n_prototypes: int = 6
    compute_exact: bool = False
    use_hopfield_relax: bool = False
    exact_reg: float = 1e-3
    use_lexical: bool = True
    seed: int = 42
    device: str = "auto"

    n_facets: int = 3
    root_hidden: int = 96
    aux_hidden: int = 48
    branch_hidden: int = 32
    count_gamma: float = 1.5
    n_intra_leaf_negs: int = 8
    lse_p0_weight: float = 0.25
    use_soft_tree: bool = True
    soft_depth: int = 10
    soft_asym_rank: int = 32
    use_hop2_bridge: bool = True
    use_adaptive_beam: bool = True

    backbone_name: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    content_addressed: bool = True
    top_k_layers: int = 3
    lora_rank: int = 12
    lora_alpha: float = 24.0
    lora_dropout: float = 0.08
    include_ffn_lora: bool = False
    use_token_attn: bool = True
    use_leaf_token_routing: bool = True
    use_leaf_token_attn: bool = True
    use_dynamic_proto: bool = True
    attn_dim: int = 96
    attn_heads: int = 4
    tok_proj_rank: int = 48
    pos_loss_mode: str = "hybrid"
    n_hard_neg_text: int = 6
    n_rand_neg_text: int = 58
    n_intra_leaf_negs_text: int = 6
    max_query_len: int = 128
