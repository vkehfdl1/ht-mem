pub mod bert;

pub use bert::{BertConfig, CandleBertEncoder, CandleDeviceKind, PoolingMode};
use ht_mem::{HtMemBundle, HtMemRuntime, NoSparseEncoder, Result};
use std::path::Path;

pub fn open_bundle_runtime<P: AsRef<Path>>(
    bundle_dir: P,
    device_kind: CandleDeviceKind,
) -> Result<HtMemRuntime<CandleBertEncoder, NoSparseEncoder>> {
    let bundle = HtMemBundle::load(bundle_dir)?;
    let encoder = CandleBertEncoder::from_bundle(&bundle, device_kind)?;
    HtMemRuntime::new(bundle, encoder)
}
