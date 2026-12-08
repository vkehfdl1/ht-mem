use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartitionerMode {
    Auto,
    EmeansSoftband,
    EmeansStrict,
    EmeansSpherical,
    HybridEmeans,
    BalancedKmeans,
    Lloyd,
}

impl PartitionerMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::EmeansSoftband => "emeans_softband",
            Self::EmeansStrict => "emeans_strict",
            Self::EmeansSpherical => "emeans_spherical",
            Self::HybridEmeans => "hybrid_emeans",
            Self::BalancedKmeans => "balanced_kmeans",
            Self::Lloyd => "lloyd",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "emeans_softband" => Some(Self::EmeansSoftband),
            "emeans_strict" => Some(Self::EmeansStrict),
            "emeans_spherical" => Some(Self::EmeansSpherical),
            "hybrid_emeans" => Some(Self::HybridEmeans),
            "balanced_kmeans" => Some(Self::BalancedKmeans),
            "lloyd" => Some(Self::Lloyd),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchLaw {
    Throughput,
    Quality,
    Auto,
}

impl BatchLaw {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Throughput => "throughput",
            Self::Quality => "quality",
            Self::Auto => "auto",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "throughput" => Some(Self::Throughput),
            "quality" => Some(Self::Quality),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RootOverlapMode {
    Margin,
    Ratio,
    None,
}

impl RootOverlapMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Margin => "margin",
            Self::Ratio => "ratio",
            Self::None => "none",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "margin" => Some(Self::Margin),
            "ratio" => Some(Self::Ratio),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SparseScalpelMode {
    None,
    Residual,
    LocalIdf,
    LocalIdfLift,
}

impl SparseScalpelMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Residual => "residual",
            Self::LocalIdf => "local_idf",
            Self::LocalIdfLift => "local_idf_lift",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "none" => Some(Self::None),
            "residual" => Some(Self::Residual),
            "local_idf" => Some(Self::LocalIdf),
            "local_idf_lift" => Some(Self::LocalIdfLift),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SparseProtoMode {
    Mean,
    Max,
    Blend,
}

impl SparseProtoMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Max => "max",
            Self::Blend => "blend",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "mean" => Some(Self::Mean),
            "max" => Some(Self::Max),
            "blend" => Some(Self::Blend),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HtMemConfig {
    pub depth: usize,
    pub n_branches: usize,
    pub max_leaf_docs: usize,
    pub balanced: bool,
    pub partitioner: PartitionerMode,
    pub emeans_min_n: usize,
    pub emeans_nepochs: f32,
    pub emeans_batch_law: BatchLaw,
    pub emeans_u: f32,
    pub emeans_lower_factor: f32,
    pub emeans_upper_factor: f32,
    pub target_fill: f32,
    pub min_fill: f32,
    pub bias_margin_scale: f32,
    pub root_overlap_mode: RootOverlapMode,
    pub target_root_overlap: f32,
    pub root_overlap_ratio: f32,
    pub free_slot_leaf_fill: bool,
    pub free_slot_tau_leaf: Option<f32>,
    pub cold_branch_center_alpha: f32,
    pub n_prototypes: usize,
    pub enable_dynamic_branches: bool,
    pub dynamic_novel_quantile: f32,
    pub dynamic_min_branch_docs: usize,
    pub dynamic_target_branch_size: usize,
    pub seed: u64,
    pub sparse_scalpel_mode: SparseScalpelMode,
    pub sparse_local_idf_gamma: f32,
    pub use_sparse_branch_rescue: bool,
    pub use_sparse_leaf_rescue: bool,
    pub sparse_branch_proto_mode: SparseProtoMode,
    pub sparse_branch_topk: usize,
    pub sparse_leaf_topk: usize,
    pub cold_alpha_route: f32,
    pub cold_alpha_score: f32,
}

impl Default for HtMemConfig {
    fn default() -> Self {
        Self {
            depth: 2,
            n_branches: 0,
            max_leaf_docs: 32,
            balanced: true,
            partitioner: PartitionerMode::Auto,
            emeans_min_n: 4096,
            emeans_nepochs: 5.0,
            emeans_batch_law: BatchLaw::Throughput,
            emeans_u: 0.005,
            emeans_lower_factor: 0.70,
            emeans_upper_factor: 1.35,
            target_fill: 0.80,
            min_fill: 0.30,
            bias_margin_scale: 0.45,
            root_overlap_mode: RootOverlapMode::Margin,
            target_root_overlap: 1.20,
            root_overlap_ratio: 0.93,
            free_slot_leaf_fill: true,
            free_slot_tau_leaf: None,
            cold_branch_center_alpha: 0.0,
            n_prototypes: 6,
            enable_dynamic_branches: true,
            dynamic_novel_quantile: 0.20,
            dynamic_min_branch_docs: 0,
            dynamic_target_branch_size: 1100,
            seed: 42,
            sparse_scalpel_mode: SparseScalpelMode::None,
            sparse_local_idf_gamma: 0.0,
            use_sparse_branch_rescue: true,
            use_sparse_leaf_rescue: false,
            sparse_branch_proto_mode: SparseProtoMode::Mean,
            sparse_branch_topk: 512,
            sparse_leaf_topk: 192,
            cold_alpha_route: 0.25,
            cold_alpha_score: 0.35,
        }
    }
}

impl HtMemConfig {
    pub fn v42_default() -> Self {
        Self::default()
    }

    pub fn with_depth(mut self, depth: usize) -> Self {
        self.depth = depth.max(2);
        self
    }

    pub fn with_branches(mut self, n_branches: usize) -> Self {
        self.n_branches = n_branches;
        self
    }

    pub fn with_max_leaf_docs(mut self, max_leaf_docs: usize) -> Self {
        self.max_leaf_docs = max_leaf_docs.max(1);
        self
    }

    pub fn with_partitioner(mut self, partitioner: PartitionerMode) -> Self {
        self.partitioner = partitioner;
        self
    }

    pub fn with_branch_centering(mut self, alpha: f32) -> Self {
        self.cold_branch_center_alpha = alpha;
        self
    }

    pub fn with_sparse_scalpel(mut self, mode: SparseScalpelMode, gamma: f32) -> Self {
        self.sparse_scalpel_mode = mode;
        self.sparse_local_idf_gamma = gamma;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}
