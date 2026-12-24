use crate::runtime::{ScoredDocument, SearchOutput};
use crate::HtMemEngine;
use ht_mem_core::{CsrMatrix, HtMemError, Result, SearchResult};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

pub const BUNDLE_FORMAT: &str = "ht-mem-bundle";
pub const BUNDLE_SCHEMA_VERSION: u32 = 1;
pub const HT_MEM_VERSION: &str = "0.5.2";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DenseEncoderManifest {
    pub dir: String,
    pub backbone_name: String,
    pub architecture: String,
    pub pooling: String,
    #[serde(default)]
    pub normalize_tokens: bool,
    #[serde(default)]
    pub query_prefix: String,
    #[serde(default)]
    pub prefix_tokens: usize,
    #[serde(default = "default_max_query_len")]
    pub max_query_len: usize,
    pub dim: usize,
    #[serde(default)]
    pub lora_merged: bool,
}

fn default_max_query_len() -> usize {
    128
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparseEncoderManifest {
    pub model_name: String,
    #[serde(default)]
    pub query_prefix: String,
    #[serde(default)]
    pub doc_prefix: String,
    pub vocab_dim: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundleManifest {
    pub format: String,
    pub schema_version: u32,
    pub ht_mem_version: String,
    pub mode: String,
    #[serde(default)]
    pub head_type: Option<String>,
    pub index_file: String,
    pub doc_ids_file: String,
    pub n_docs: usize,
    pub dim: usize,
    pub depth: usize,
    pub has_sparse: bool,
    pub has_text_model: bool,
    pub default_beams: Vec<usize>,
    #[serde(default)]
    pub dense_encoder: Option<DenseEncoderManifest>,
    #[serde(default)]
    pub sparse_encoder: Option<SparseEncoderManifest>,
}

#[derive(Debug, Clone)]
pub struct HtMemBundle {
    pub manifest: BundleManifest,
    pub engine: HtMemEngine,
    pub doc_ids: Vec<String>,
    pub root_dir: Option<PathBuf>,
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if src_path.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else {
            fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

impl HtMemBundle {
    pub fn from_engine(
        engine: HtMemEngine,
        doc_ids: Vec<String>,
        mode: impl Into<String>,
    ) -> Result<Self> {
        let n_docs = engine.index.n_docs;
        if doc_ids.len() != n_docs {
            return Err(HtMemError::InvalidArgument(format!(
                "doc_ids length {} != index n_docs {}",
                doc_ids.len(),
                n_docs
            )));
        }
        let depth = engine.index.cfg.depth;
        let default_beams = if depth == 2 {
            vec![8, 28]
        } else {
            let mut b = vec![6; depth.saturating_sub(1)];
            b.push(28);
            b
        };
        let head_type = engine
            .text_model
            .as_ref()
            .map(|m| m.head_type().to_string());
        let manifest = BundleManifest {
            format: BUNDLE_FORMAT.to_string(),
            schema_version: BUNDLE_SCHEMA_VERSION,
            ht_mem_version: HT_MEM_VERSION.to_string(),
            mode: mode.into(),
            head_type,
            index_file: "index.htmm".to_string(),
            doc_ids_file: "doc_ids.json".to_string(),
            n_docs,
            dim: engine.index.dim,
            depth,
            has_sparse: engine.index.has_sparse,
            has_text_model: engine.text_model.is_some(),
            default_beams,
            dense_encoder: None,
            sparse_encoder: None,
        };
        Ok(Self {
            manifest,
            engine,
            doc_ids,
            root_dir: None,
        })
    }

    pub fn load<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let root = dir.as_ref().to_path_buf();
        let manifest_path = root.join("manifest.json");
        let raw_manifest = fs::read_to_string(&manifest_path)?;
        let manifest: BundleManifest = serde_json::from_str(&raw_manifest).map_err(|e| {
            HtMemError::Format(format!("invalid bundle manifest.json: {e}"))
        })?;
        if manifest.format != BUNDLE_FORMAT {
            return Err(HtMemError::Format(format!(
                "unexpected bundle format {}",
                manifest.format
            )));
        }
        if manifest.schema_version != BUNDLE_SCHEMA_VERSION {
            return Err(HtMemError::Format(format!(
                "unsupported bundle schema_version {}",
                manifest.schema_version
            )));
        }
        let index_path = root.join(&manifest.index_file);
        let engine = HtMemEngine::load(&index_path)?;
        let doc_ids_path = root.join(&manifest.doc_ids_file);
        let raw_ids = fs::read_to_string(&doc_ids_path)?;
        let doc_ids: Vec<String> = serde_json::from_str(&raw_ids).map_err(|e| {
            HtMemError::Format(format!("invalid bundle doc_ids.json: {e}"))
        })?;
        if doc_ids.len() != engine.index.n_docs {
            return Err(HtMemError::Format(format!(
                "bundle doc_ids length {} != index n_docs {}",
                doc_ids.len(),
                engine.index.n_docs
            )));
        }
        Ok(Self {
            manifest,
            engine,
            doc_ids,
            root_dir: Some(root),
        })
    }

    pub fn save<P: AsRef<Path>>(&mut self, dir: P) -> Result<()> {
        let target = dir.as_ref().to_path_buf();
        fs::create_dir_all(&target)?;
        if let Some(enc) = &self.manifest.dense_encoder {
            if let Some(prev_root) = &self.root_dir {
                let src_enc = prev_root.join(&enc.dir);
                let dst_enc = target.join(&enc.dir);
                if src_enc.exists() && src_enc != dst_enc {
                    copy_dir_recursive(&src_enc, &dst_enc)?;
                }
            }
        }
        self.manifest.n_docs = self.engine.index.n_docs;
        self.manifest.dim = self.engine.index.dim;
        self.manifest.depth = self.engine.index.cfg.depth;
        self.manifest.has_sparse = self.engine.index.has_sparse;
        self.manifest.has_text_model = self.engine.text_model.is_some();
        self.manifest.head_type = self
            .engine
            .text_model
            .as_ref()
            .map(|m| m.head_type().to_string());

        self.engine.save(target.join(&self.manifest.index_file))?;
        let ids_json = serde_json::to_string(&self.doc_ids).map_err(|e| {
            HtMemError::Format(format!("failed to serialize doc_ids.json: {e}"))
        })?;
        fs::write(target.join(&self.manifest.doc_ids_file), ids_json)?;

        let manifest_json = serde_json::to_string_pretty(&self.manifest).map_err(|e| {
            HtMemError::Format(format!("failed to serialize manifest.json: {e}"))
        })?;
        fs::write(target.join("manifest.json"), manifest_json)?;
        self.root_dir = Some(target);
        Ok(())
    }

    pub fn doc_id(&self, internal_id: i32) -> Option<&str> {
        if internal_id < 0 {
            return None;
        }
        self.doc_ids.get(internal_id as usize).map(|s| s.as_str())
    }

    pub fn dense_encoder_dir(&self) -> Option<PathBuf> {
        let root = self.root_dir.as_ref()?;
        let enc = self.manifest.dense_encoder.as_ref()?;
        Some(root.join(&enc.dir))
    }

    pub fn default_beams(&self) -> &[usize] {
        &self.manifest.default_beams
    }

    pub fn default_depth2_beams(&self) -> (usize, usize) {
        let b = &self.manifest.default_beams;
        if b.len() >= 2 {
            (b[0], b[1])
        } else {
            (8, 28)
        }
    }

    pub fn add_document_with_id(
        &mut self,
        doc_id: impl Into<String>,
        doc_emb: &[f32],
        doc_sparse: Option<&CsrMatrix>,
    ) -> Result<i32> {
        let internal_id = self.engine.add_document(doc_emb, doc_sparse)?;
        self.doc_ids.push(doc_id.into());
        self.manifest.n_docs = self.engine.index.n_docs;
        Ok(internal_id)
    }

    pub fn resolve_hits(&self, res: &SearchResult) -> SearchOutput {
        let mut hits = Vec::with_capacity(res.doc_ids.len());
        for (&iid, &score) in res.doc_ids.iter().zip(res.scores.iter()) {
            if iid < 0 {
                continue;
            }
            let doc_id = self
                .doc_id(iid)
                .map(|s| s.to_string())
                .unwrap_or_else(|| iid.to_string());
            hits.push(ScoredDocument {
                doc_id,
                internal_id: iid,
                score,
            });
        }
        SearchOutput {
            hits,
            active_pct: res.active_pct,
        }
    }
}
