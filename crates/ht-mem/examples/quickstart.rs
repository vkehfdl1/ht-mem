use ht_mem::{
    compute_informative_fraction, l2_normalize_rows, HtMemEngine, PartitionerMode,
    SparseScalpelMode,
};
use std::time::Instant;

fn main() -> ht_mem::Result<()> {
    let n_docs = 5_000usize;
    let dim = 64usize;
    let mut raw = vec![0.0f32; n_docs * dim];
    let mut state = 42u64;
    let mut next_f32 = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 33) as f32) / (u32::MAX as f32);
        u * 2.0 - 1.0
    };
    let n_clusters = 24usize;
    let mut centers = vec![0.0f32; n_clusters * dim];
    for v in centers.iter_mut() {
        *v = next_f32();
    }
    let centers = l2_normalize_rows(&centers, n_clusters, dim, 1e-12);
    for i in 0..n_docs {
        let c = i % n_clusters;
        for d in 0..dim {
            raw[i * dim + d] = centers[c * dim + d] + 0.25 * next_f32();
        }
    }
    let doc_embs = l2_normalize_rows(&raw, n_docs, dim, 1e-12);

    let t0 = Instant::now();
    let engine = HtMemEngine::builder()
        .depth(2)
        .max_leaf_docs(32)
        .partitioner(PartitionerMode::Auto)
        .branch_center_alpha(0.35)
        .sparse_scalpel(SparseScalpelMode::Residual, 0.25)
        .build()
        .fit_index(&doc_embs, n_docs, dim)?;
    let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let stats = engine.structural_stats();
    let q_idx = 1234usize;
    let t1 = Instant::now();
    let res = engine.search(&doc_embs[q_idx * dim..(q_idx + 1) * dim], None, 5)?;
    let q_us = t1.elapsed().as_secs_f64() * 1e6;

    let hygiene = compute_informative_fraction(
        &["Detailed enterprise contract clause explaining indemnification caps, liability carve-outs, and termination remedies."],
        80,
    );

    println!(
        "HT-MEM v4.2 Rust | N={} dim={} | part={} | build={:.1}ms | fill={:.1}% | RAM={:.2}MB | q={:.1}us | top1={} | act={:.2}% | hygiene={:.2}",
        stats.n_docs,
        dim,
        stats.root_partitioner_used,
        build_ms,
        stats.fill_ratio_pct,
        stats.total_ram_mb,
        q_us,
        res.doc_ids[0],
        res.active_pct,
        hygiene,
    );
    assert_eq!(res.doc_ids[0], q_idx as i32);
    Ok(())
}
