use crate::bundle::HtMemBundle;
use ht_mem_core::{CsrMatrix, HtMemError, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct EncodedQuery {
    pub cls_norm: Vec<f32>,
    pub h_tok: Option<Vec<f32>>,
    pub seq_len: usize,
    pub raw_mask: Option<Vec<bool>>,
}

impl EncodedQuery {
    pub fn dense_only(cls_norm: Vec<f32>) -> Self {
        Self {
            cls_norm,
            h_tok: None,
            seq_len: 0,
            raw_mask: None,
        }
    }

    pub fn with_tokens(
        cls_norm: Vec<f32>,
        h_tok: Vec<f32>,
        seq_len: usize,
        raw_mask: Vec<bool>,
    ) -> Self {
        Self {
            cls_norm,
            h_tok: Some(h_tok),
            seq_len,
            raw_mask: Some(raw_mask),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SparseQuery {
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
}

impl SparseQuery {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn new(indices: Vec<u32>, values: Vec<f32>) -> Self {
        Self { indices, values }
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredDocument {
    pub doc_id: String,
    pub internal_id: i32,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchOutput {
    pub hits: Vec<ScoredDocument>,
    pub active_pct: f32,
}

pub trait DenseQueryEncoder: Send + Sync {
    fn dim(&self) -> usize;

    fn encode_query(&self, query: &str) -> Result<EncodedQuery>;

    fn encode_queries(&self, queries: &[&str]) -> Result<Vec<EncodedQuery>> {
        queries.iter().map(|q| self.encode_query(q)).collect()
    }
}

pub trait SparseQueryEncoder: Send + Sync {
    fn is_enabled(&self) -> bool {
        true
    }

    fn encode_sparse_query(&self, query: &str) -> Result<SparseQuery>;

    fn encode_sparse_queries(&self, queries: &[&str]) -> Result<Vec<SparseQuery>> {
        queries.iter().map(|q| self.encode_sparse_query(q)).collect()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct NoSparseEncoder;

impl SparseQueryEncoder for NoSparseEncoder {
    fn is_enabled(&self) -> bool {
        false
    }

    fn encode_sparse_query(&self, _query: &str) -> Result<SparseQuery> {
        Ok(SparseQuery::empty())
    }
}

pub struct HtMemRuntime<D: DenseQueryEncoder, S: SparseQueryEncoder = NoSparseEncoder> {
    bundle: HtMemBundle,
    dense_encoder: D,
    sparse_encoder: S,
}

impl<D: DenseQueryEncoder> HtMemRuntime<D, NoSparseEncoder> {
    pub fn new(bundle: HtMemBundle, dense_encoder: D) -> Result<Self> {
        Self::with_sparse(bundle, dense_encoder, NoSparseEncoder)
    }
}

impl<D: DenseQueryEncoder, S: SparseQueryEncoder> HtMemRuntime<D, S> {
    pub fn with_sparse(
        bundle: HtMemBundle,
        dense_encoder: D,
        sparse_encoder: S,
    ) -> Result<Self> {
        let index_dim = bundle.engine.index.dim;
        if index_dim > 0 && dense_encoder.dim() != index_dim {
            return Err(HtMemError::InvalidArgument(format!(
                "encoder dim {} != index dim {}",
                dense_encoder.dim(),
                index_dim
            )));
        }
        Ok(Self {
            bundle,
            dense_encoder,
            sparse_encoder,
        })
    }

    pub fn bundle(&self) -> &HtMemBundle {
        &self.bundle
    }

    pub fn bundle_mut(&mut self) -> &mut HtMemBundle {
        &mut self.bundle
    }

    pub fn dense_encoder(&self) -> &D {
        &self.dense_encoder
    }

    pub fn sparse_encoder(&self) -> &S {
        &self.sparse_encoder
    }

    pub fn search_encoded(
        &self,
        encoded: &EncodedQuery,
        sparse: Option<&SparseQuery>,
        beams: Option<&[usize]>,
        top_k: usize,
    ) -> Result<SearchOutput> {
        let eff_beams = match beams {
            Some(b) if !b.is_empty() => b,
            _ => self.bundle.default_beams(),
        };
        let sp_row = sparse.and_then(|sq| {
            if sq.is_empty() {
                None
            } else {
                Some((sq.indices.as_slice(), sq.values.as_slice()))
            }
        });

        let raw = if self.bundle.engine.text_model.is_some() {
            let (kb, kl) = if eff_beams.len() >= 2 {
                (eff_beams[0], eff_beams[1])
            } else {
                self.bundle.default_depth2_beams()
            };
            let h_tok_arg = encoded
                .h_tok
                .as_deref()
                .map(|v| (v, encoded.seq_len));
            self.bundle.engine.search_text_encoded(
                &encoded.cls_norm,
                h_tok_arg,
                encoded.raw_mask.as_deref(),
                sp_row,
                kb,
                kl,
                top_k,
            )?
        } else if self.bundle.engine.index.has_sparse && sp_row.is_some() {
            let (qc, qv) = sp_row.unwrap();
            let beam_pair = if eff_beams.len() >= 2 {
                Some((eff_beams[0], eff_beams[1]))
            } else {
                None
            };
            self.bundle
                .engine
                .search_dual(&encoded.cls_norm, qc, qv, beam_pair, top_k)?
        } else {
            let beam_opt = if eff_beams.is_empty() {
                None
            } else {
                Some(eff_beams)
            };
            self.bundle
                .engine
                .search(&encoded.cls_norm, beam_opt, top_k)?
        };
        Ok(self.bundle.resolve_hits(&raw))
    }

    pub fn search_text(&self, query: &str, top_k: usize) -> Result<SearchOutput> {
        self.search_text_with_beams(query, None, top_k)
    }

    pub fn search_text_with_beams(
        &self,
        query: &str,
        beams: Option<&[usize]>,
        top_k: usize,
    ) -> Result<SearchOutput> {
        let encoded = self.dense_encoder.encode_query(query)?;
        let sparse = if self.bundle.engine.index.has_sparse && self.sparse_encoder.is_enabled() {
            Some(self.sparse_encoder.encode_sparse_query(query)?)
        } else {
            None
        };
        self.search_encoded(&encoded, sparse.as_ref(), beams, top_k)
    }

    pub fn search_text_batch(
        &self,
        queries: &[&str],
        beams: Option<&[usize]>,
        top_k: usize,
        encode_batch_size: usize,
    ) -> Result<Vec<SearchOutput>> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        let bs = encode_batch_size.max(1);
        let use_sparse = self.bundle.engine.index.has_sparse && self.sparse_encoder.is_enabled();
        let mut encoded_all = Vec::with_capacity(queries.len());
        let mut sparse_all: Option<Vec<SparseQuery>> = if use_sparse {
            Some(Vec::with_capacity(queries.len()))
        } else {
            None
        };

        for chunk in queries.chunks(bs) {
            let enc_chunk = self.dense_encoder.encode_queries(chunk)?;
            encoded_all.extend(enc_chunk);
            if let Some(ref mut sp_vec) = sparse_all {
                let sp_chunk = self.sparse_encoder.encode_sparse_queries(chunk)?;
                sp_vec.extend(sp_chunk);
            }
        }

        let n = encoded_all.len();
        if rayon::current_num_threads() <= 1 || n <= 1 {
            (0..n)
                .map(|i| {
                    let sp = sparse_all.as_ref().map(|v| &v[i]);
                    self.search_encoded(&encoded_all[i], sp, beams, top_k)
                })
                .collect()
        } else {
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let sp = sparse_all.as_ref().map(|v| &v[i]);
                    self.search_encoded(&encoded_all[i], sp, beams, top_k)
                })
                .collect()
        }
    }

    pub fn add_document_with_id(
        &mut self,
        doc_id: impl Into<String>,
        doc_emb: &[f32],
        doc_sparse: Option<&CsrMatrix>,
    ) -> Result<i32> {
        self.bundle
            .add_document_with_id(doc_id, doc_emb, doc_sparse)
    }

    pub fn save_bundle<P: AsRef<Path>>(&mut self, dir: P) -> Result<()> {
        self.bundle.save(dir)
    }
}
