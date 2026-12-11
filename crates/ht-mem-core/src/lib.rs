pub mod config;
pub mod error;
pub mod index;
pub mod io;
pub mod kmeans;
pub mod math;
pub mod metrics;
pub mod neural;
pub mod sparse;

pub use config::{
    BatchLaw, HtMemConfig, PartitionerMode, RootOverlapMode, SparseProtoMode, SparseScalpelMode,
};
pub use error::{HtMemError, Result};
pub use index::{AddDocumentsReport, PackedHtMemIndex, SearchResult, StructuralStats};
pub use io::{
    load_snapshot, read_csr_bin, read_encoded_queries_bin, read_f32_matrix_bin, save_snapshot,
    write_search_results_bin,
};
pub use kmeans::{
    balanced_spherical_kmeans, emeans_balanced, emeans_spherical, fast_spherical_kmeans,
    partition_vectors, tiered_bounded_leaves, PartitionParams,
};
pub use math::{
    compute_informative_fraction, dot_f32, gini_coefficient, l2_normalize_rows, l2_normalize_vec,
    zscore,
};
pub use metrics::{assert_zero_leakage, evaluate_rankings, RetrievalMetrics};
pub use neural::{
    build_content_mask, CrossAttnModelWeights, ModalityGateWeights, PolyTreeModelWeights,
    ResidualMlpWeights, TextTreeModelWeights, TokenCrossAttnWeights,
};
pub use sparse::{
    build_leaf_sparse_csr, build_sparse_group_prototypes, compute_sparse_query_stats, CsrMatrix,
};
