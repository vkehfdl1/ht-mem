from .config import HTMemConfig
from .engine import HTMemEngine
from .hnsw_backend import HNSWMultiViewIndex, faiss_available
from .hybrid import HybridHTMemEngine, fuse_candidate_maps
from .lora_encoder import (
    BGE_QUERY_PREFIX,
    GEMMA2_DOC_PREFIX,
    GEMMA2_MODEL_NAME,
    GEMMA2_QUERY_PREFIX,
    LoRALinear,
    TopKLoRAEncoder,
    resolve_backbone_dtype,
    resolve_query_prefix,
)
from .math_ops import (
    add_leaf_margin_overlap_in_branch,
    assign_root_by_cosine_margin,
    balanced_bounded_leaves,
    balanced_spherical_kmeans,
    build_sparse_group_prototypes,
    compute_sparse_query_stats,
    l2_normalize_np,
)
from .metrics import (
    all_gold_recall_at_k,
    assert_zero_leakage,
    evaluate_full_metrics,
    evaluate_rankings,
    filter_leak_free,
    scores_to_rankings,
)
from .neural_modules import (
    ConfidenceAdaptiveModalityGate,
    ContentAddressedTextTreeModule,
    MultiViewTreeHead,
    PrototypeTokenCrossAttention,
    ResidualMLPExpert,
)
from .packed_index import PackedHTMemIndex
from .partitioners import (
    compute_informative_fraction,
    emeans_available,
    partition_vectors,
    resolve_emeans_backend,
    tiered_bounded_leaves,
)
from .query_tuner import (
    QueryTunerConfig,
    TuneResult,
    ZeroReembedQueryTuner,
    spherical_kmeans_clusters,
)
from .rust_interop import (
    export_bundle_from_engine,
    export_engine_to_htmm,
    read_search_results_bin,
    write_csr_bin,
    write_encoded_queries_bin,
    write_f32_matrix_bin,
)
from .sparse_encoder import SpladeEncoder
from .sparse_ht_mem import SparseHTMemConfig, SparseHTMemEngine

__all__ = [
    "BGE_QUERY_PREFIX",
    "ConfidenceAdaptiveModalityGate",
    "ContentAddressedTextTreeModule",
    "GEMMA2_DOC_PREFIX",
    "GEMMA2_MODEL_NAME",
    "GEMMA2_QUERY_PREFIX",
    "HTMemConfig",
    "HTMemEngine",
    "HNSWMultiViewIndex",
    "HybridHTMemEngine",
    "LoRALinear",
    "MultiViewTreeHead",
    "PackedHTMemIndex",
    "PrototypeTokenCrossAttention",
    "QueryTunerConfig",
    "ResidualMLPExpert",
    "SparseHTMemConfig",
    "SparseHTMemEngine",
    "SpladeEncoder",
    "TopKLoRAEncoder",
    "TuneResult",
    "ZeroReembedQueryTuner",
    "add_leaf_margin_overlap_in_branch",
    "all_gold_recall_at_k",
    "assert_zero_leakage",
    "assign_root_by_cosine_margin",
    "balanced_bounded_leaves",
    "balanced_spherical_kmeans",
    "build_sparse_group_prototypes",
    "compute_informative_fraction",
    "compute_sparse_query_stats",
    "emeans_available",
    "evaluate_full_metrics",
    "evaluate_rankings",
    "export_bundle_from_engine",
    "export_engine_to_htmm",
    "faiss_available",
    "filter_leak_free",
    "fuse_candidate_maps",
    "l2_normalize_np",
    "partition_vectors",
    "read_search_results_bin",
    "resolve_backbone_dtype",
    "resolve_emeans_backend",
    "resolve_query_prefix",
    "scores_to_rankings",
    "spherical_kmeans_clusters",
    "tiered_bounded_leaves",
    "write_csr_bin",
    "write_encoded_queries_bin",
    "write_f32_matrix_bin",
]
