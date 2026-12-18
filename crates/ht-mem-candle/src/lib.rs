pub mod bert;
pub mod qwen3;

pub use bert::{BertConfig, CandleBertEncoder, CandleDeviceKind, PoolingMode};
use ht_mem::{DenseQueryEncoder, EncodedQuery, HtMemBundle, HtMemError, HtMemRuntime, NoSparseEncoder, Result};
pub use qwen3::{CandleQwen3Encoder, Qwen3Config};
use std::path::Path;

pub enum CandleQueryEncoder {
    Bert(CandleBertEncoder),
    Qwen3(CandleQwen3Encoder),
}

impl CandleQueryEncoder {
    pub fn from_bundle(bundle: &HtMemBundle, device_kind: CandleDeviceKind) -> Result<Self> {
        let meta = bundle.manifest.dense_encoder.as_ref().ok_or_else(|| {
            HtMemError::InvalidState(
                "bundle manifest has no dense_encoder metadata for local Candle inference"
                    .to_string(),
            )
        })?;
        match meta.architecture.trim().to_ascii_lowercase().as_str() {
            "qwen3" => Ok(Self::Qwen3(CandleQwen3Encoder::from_bundle(
                bundle,
                device_kind,
            )?)),
            _ => Ok(Self::Bert(CandleBertEncoder::from_bundle(
                bundle,
                device_kind,
            )?)),
        }
    }

    pub fn device_label(&self) -> &'static str {
        match self {
            Self::Bert(enc) => enc.device_label(),
            Self::Qwen3(enc) => enc.device_label(),
        }
    }
}

impl DenseQueryEncoder for CandleQueryEncoder {
    fn dim(&self) -> usize {
        match self {
            Self::Bert(enc) => enc.dim(),
            Self::Qwen3(enc) => enc.dim(),
        }
    }

    fn encode_query(&self, query: &str) -> Result<EncodedQuery> {
        match self {
            Self::Bert(enc) => enc.encode_query(query),
            Self::Qwen3(enc) => enc.encode_query(query),
        }
    }

    fn encode_queries(&self, queries: &[&str]) -> Result<Vec<EncodedQuery>> {
        match self {
            Self::Bert(enc) => enc.encode_queries(queries),
            Self::Qwen3(enc) => enc.encode_queries(queries),
        }
    }
}

pub fn open_bundle_runtime<P: AsRef<Path>>(
    bundle_dir: P,
    device_kind: CandleDeviceKind,
) -> Result<HtMemRuntime<CandleQueryEncoder, NoSparseEncoder>> {
    let bundle = HtMemBundle::load(bundle_dir)?;
    let encoder = CandleQueryEncoder::from_bundle(&bundle, device_kind)?;
    HtMemRuntime::new(bundle, encoder)
}
