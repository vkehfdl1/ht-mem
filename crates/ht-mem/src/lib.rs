pub mod bundle;
pub mod runtime;

pub use bundle::{
    BundleManifest, DenseEncoderManifest, HtMemBundle, SparseEncoderManifest, BUNDLE_FORMAT,
    BUNDLE_SCHEMA_VERSION, HT_MEM_VERSION,
};
pub use ht_mem_core::*;
pub use runtime::{
    DenseQueryEncoder, EncodedQuery, HtMemRuntime, NoSparseEncoder, ScoredDocument, SearchOutput,
    SparseQuery, SparseQueryEncoder,
};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct HtMemEngine {
    pub index: PackedHtMemIndex,
    pub text_model: Option<TextTreeModelWeights>,
}

impl HtMemEngine {
    pub fn new(cfg: HtMemConfig) -> Self {
        Self {
            index: PackedHtMemIndex::new(cfg),
            text_model: None,
        }
    }

    pub fn builder() -> HtMemBuilder {
        HtMemBuilder {
            cfg: HtMemConfig::default(),
        }
    }

    pub fn fit_index(mut self, doc_embs: &[f32], n_docs: usize, dim: usize) -> Result<Self> {
        self.index.build(doc_embs, n_docs, dim)?;
        Ok(self)
    }

    pub fn fit_index_with_sparse(
        mut self,
        doc_embs: &[f32],
        n_docs: usize,
        dim: usize,
        doc_sparse: CsrMatrix,
    ) -> Result<Self> {
        self.index.build(doc_embs, n_docs, dim)?;
        self.index
            .attach_sparse_keys(doc_sparse, None, None, None, None, None, None)?;
        Ok(self)
    }

    pub fn attach_sparse_keys(&mut self, doc_sparse: CsrMatrix) -> Result<&mut Self> {
        self.index
            .attach_sparse_keys(doc_sparse, None, None, None, None, None, None)?;
        Ok(self)
    }

    pub fn fit_zero_label(&mut self, span_mean_embs: &[f32], focal_beta: f32) -> Result<&mut Self> {
        if focal_beta > 0.0 {
            self.index.apply_focal_span_keys(span_mean_embs, focal_beta)?;
        }
        Ok(self)
    }

    pub fn add_document(&mut self, doc_emb: &[f32], doc_sparse: Option<&CsrMatrix>) -> Result<i32> {
        self.index.add_document(doc_emb, doc_sparse)
    }

    pub fn add_documents(
        &mut self,
        doc_embs: &[f32],
        n_stream: usize,
        doc_sparse: Option<&CsrMatrix>,
        flush_remaining: bool,
    ) -> Result<AddDocumentsReport> {
        self.index
            .add_documents(doc_embs, n_stream, doc_sparse, flush_remaining)
    }

    pub fn search(
        &self,
        query_emb: &[f32],
        beams: Option<&[usize]>,
        top_k: usize,
    ) -> Result<SearchResult> {
        self.index
            .search_packed_cold_single(query_emb, beams, top_k, None)
    }

    pub fn search_batch(
        &self,
        query_embs: &[f32],
        n_queries: usize,
        beams: Option<&[usize]>,
        top_k: usize,
    ) -> Result<Vec<SearchResult>> {
        self.index
            .search_packed_cold_batch(query_embs, n_queries, beams, top_k, None)
    }

    pub fn search_dual(
        &self,
        query_emb: &[f32],
        q_cols: &[u32],
        q_vals: &[f32],
        beams: Option<(usize, usize)>,
        top_k: usize,
    ) -> Result<SearchResult> {
        self.index.search_packed_cold_dual_single(
            query_emb,
            q_cols,
            q_vals,
            self.index.cfg.cold_alpha_route,
            self.index.cfg.cold_alpha_score,
            self.index.cfg.use_sparse_branch_rescue,
            self.index.cfg.use_sparse_leaf_rescue,
            beams,
            top_k,
            None,
            None,
        )
    }

    pub fn search_dual_batch(
        &self,
        query_embs: &[f32],
        q_sparse: &CsrMatrix,
        beams: Option<(usize, usize)>,
        top_k: usize,
    ) -> Result<Vec<SearchResult>> {
        self.index.search_packed_cold_dual_batch(
            query_embs,
            q_sparse,
            self.index.cfg.cold_alpha_route,
            self.index.cfg.cold_alpha_score,
            self.index.cfg.use_sparse_branch_rescue,
            self.index.cfg.use_sparse_leaf_rescue,
            beams,
            top_k,
            None,
        )
    }

    pub fn search_text_encoded(
        &self,
        cls_norm: &[f32],
        h_tok: Option<(&[f32], usize)>,
        raw_mask: Option<&[bool]>,
        q_sparse_row: Option<(&[u32], &[f32])>,
        beam_branches: usize,
        beam_leaves: usize,
        top_k: usize,
    ) -> Result<SearchResult> {
        let model = self.text_model.as_ref().ok_or_else(|| {
            HtMemError::InvalidState("no TextTreeModelWeights attached to engine".to_string())
        })?;
        model.score_encoded_single(
            &self.index,
            cls_norm,
            h_tok,
            raw_mask,
            q_sparse_row,
            beam_branches,
            beam_leaves,
            top_k,
        )
    }

    pub fn structural_stats(&self) -> StructuralStats {
        self.index.structural_stats()
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        save_snapshot(path, &self.index, self.text_model.as_ref())
    }

    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let (index, text_model) = load_snapshot(path)?;
        Ok(Self { index, text_model })
    }
}

pub struct HtMemBuilder {
    cfg: HtMemConfig,
}

impl HtMemBuilder {
    pub fn depth(mut self, depth: usize) -> Self {
        self.cfg.depth = depth.max(2);
        self
    }

    pub fn branches(mut self, n_branches: usize) -> Self {
        self.cfg.n_branches = n_branches;
        self
    }

    pub fn max_leaf_docs(mut self, max_leaf_docs: usize) -> Self {
        self.cfg.max_leaf_docs = max_leaf_docs.max(1);
        self
    }

    pub fn partitioner(mut self, partitioner: PartitionerMode) -> Self {
        self.cfg.partitioner = partitioner;
        self
    }

    pub fn emeans_min_n(mut self, min_n: usize) -> Self {
        self.cfg.emeans_min_n = min_n;
        self
    }

    pub fn branch_center_alpha(mut self, alpha: f32) -> Self {
        self.cfg.cold_branch_center_alpha = alpha;
        self
    }

    pub fn sparse_scalpel(mut self, mode: SparseScalpelMode, gamma: f32) -> Self {
        self.cfg.sparse_scalpel_mode = mode;
        self.cfg.sparse_local_idf_gamma = gamma;
        self
    }

    pub fn dynamic_branches(mut self, enabled: bool) -> Self {
        self.cfg.enable_dynamic_branches = enabled;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.cfg.seed = seed;
        self
    }

    pub fn build(self) -> HtMemEngine {
        HtMemEngine::new(self.cfg)
    }
}
