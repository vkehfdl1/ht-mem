use clap::{Parser, Subcommand};
use ht_mem::{
    read_csr_bin, read_encoded_queries_bin, read_f32_matrix_bin, write_search_results_bin,
    BatchLaw, BundleManifest, HtMemBundle, HtMemConfig, HtMemEngine, PartitionerMode,
    RootOverlapMode, SparseProtoMode, SparseScalpelMode,
};
#[cfg(feature = "candle")]
use ht_mem::SearchOutput;
#[cfg(feature = "candle")]
use ht_mem_candle::{open_bundle_runtime, CandleDeviceKind};
use rayon::prelude::*;
#[cfg(feature = "candle")]
use serde::Deserialize;
use serde::Serialize;
#[cfg(feature = "candle")]
use std::fs;
#[cfg(feature = "candle")]
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "ht-mem", version = "0.4.2")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    Build {
        #[arg(long)]
        docs: PathBuf,
        #[arg(long)]
        sparse_docs: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 2)]
        depth: usize,
        #[arg(long, default_value_t = 0)]
        branches: usize,
        #[arg(long, default_value_t = 32)]
        max_leaf_docs: usize,
        #[arg(long, default_value = "auto")]
        partitioner: String,
        #[arg(long, default_value_t = 4096)]
        emeans_min_n: usize,
        #[arg(long, default_value_t = 5.0)]
        emeans_nepochs: f32,
        #[arg(long, default_value = "throughput")]
        emeans_batch_law: String,
        #[arg(long, default_value_t = 0.005)]
        emeans_u: f32,
        #[arg(long, default_value_t = 0.70)]
        emeans_lower_factor: f32,
        #[arg(long, default_value_t = 1.35)]
        emeans_upper_factor: f32,
        #[arg(long, default_value = "margin")]
        root_overlap_mode: String,
        #[arg(long, default_value_t = 1.20)]
        target_root_overlap: f32,
        #[arg(long, default_value_t = 0.0)]
        branch_center_alpha: f32,
        #[arg(long, default_value = "none")]
        scalpel_mode: String,
        #[arg(long, default_value_t = 0.0)]
        scalpel_gamma: f32,
        #[arg(long, default_value = "mean")]
        sparse_proto_mode: String,
        #[arg(long, default_value_t = false)]
        use_sparse_leaf_rescue: bool,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },
    Query {
        #[arg(long)]
        index: PathBuf,
        #[arg(long)]
        queries: Option<PathBuf>,
        #[arg(long)]
        sparse_queries: Option<PathBuf>,
        #[arg(long)]
        encoded_queries: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value = "dense")]
        mode: String,
        #[arg(long)]
        beams: Option<String>,
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        #[arg(long)]
        alpha_route: Option<f32>,
        #[arg(long)]
        alpha_score: Option<f32>,
        #[arg(long)]
        branch_center_alpha: Option<f32>,
        #[arg(long)]
        use_branch_rescue: Option<bool>,
        #[arg(long)]
        use_leaf_rescue: Option<bool>,
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        #[arg(long, default_value_t = 1)]
        repeats: usize,
        #[arg(long, default_value_t = 1)]
        threads: usize,
    },
    #[cfg(feature = "candle")]
    SearchBundle {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        query: Option<String>,
        #[arg(long)]
        queries_file: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        jsonl: bool,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        beams: Option<String>,
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        #[arg(long, default_value_t = 32)]
        batch_size: usize,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        #[arg(long, default_value_t = 1)]
        repeats: usize,
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },
    Inspect {
        #[arg(long)]
        index: PathBuf,
    },
}

#[derive(Serialize)]
struct BuildOutput {
    build_ms: f64,
    sparse_attach_ms: f64,
    stats: ht_mem::StructuralStats,
}

#[derive(Serialize)]
struct QueryOutput {
    mode: String,
    n_queries: usize,
    threads: usize,
    mean_latency_ms: f64,
    qps: f64,
    mean_active_pct: f64,
}

#[derive(Serialize)]
struct BundleInspectOutput {
    manifest: BundleManifest,
    stats: ht_mem::StructuralStats,
}

#[cfg(feature = "candle")]
#[derive(Serialize)]
struct BundleSingleQueryOutput {
    query: String,
    device: String,
    latency_ms: f64,
    active_pct: f32,
    hits: Vec<ht_mem::ScoredDocument>,
}

#[cfg(feature = "candle")]
#[derive(Serialize)]
struct BundleBatchSummaryOutput {
    mode: String,
    device: String,
    n_queries: usize,
    batch_size: usize,
    threads: usize,
    mean_latency_ms: f64,
    qps: f64,
    mean_active_pct: f64,
}

#[cfg(feature = "candle")]
#[derive(Serialize)]
struct BundleQueryRecord {
    query: String,
    active_pct: f32,
    hits: Vec<ht_mem::ScoredDocument>,
}

#[cfg(feature = "candle")]
#[derive(Deserialize)]
struct JsonlRequest {
    query: String,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    beams: Option<Vec<usize>>,
}

#[cfg(feature = "candle")]
#[derive(Serialize)]
struct JsonlResponse {
    query: String,
    latency_ms: f64,
    result: SearchOutput,
}

fn parse_beams(spec: &Option<String>) -> Option<Vec<usize>> {
    spec.as_ref().map(|s| {
        s.split(',')
            .filter_map(|p| p.trim().parse::<usize>().ok())
            .collect()
    })
}

fn configure_threads(threads: usize) {
    if threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global();
    }
}

fn main() -> ht_mem::Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Build {
            docs,
            sparse_docs,
            out,
            depth,
            branches,
            max_leaf_docs,
            partitioner,
            emeans_min_n,
            emeans_nepochs,
            emeans_batch_law,
            emeans_u,
            emeans_lower_factor,
            emeans_upper_factor,
            root_overlap_mode,
            target_root_overlap,
            branch_center_alpha,
            scalpel_mode,
            scalpel_gamma,
            sparse_proto_mode,
            use_sparse_leaf_rescue,
            seed,
            threads,
        } => {
            configure_threads(threads);
            let (doc_embs, n_docs, dim) = read_f32_matrix_bin(&docs)?;
            let mut cfg = HtMemConfig::default();
            cfg.depth = depth;
            cfg.n_branches = branches;
            cfg.max_leaf_docs = max_leaf_docs;
            cfg.partitioner = PartitionerMode::from_name(&partitioner).unwrap_or(PartitionerMode::Auto);
            cfg.emeans_min_n = emeans_min_n;
            cfg.emeans_nepochs = emeans_nepochs;
            cfg.emeans_batch_law =
                BatchLaw::from_name(&emeans_batch_law).unwrap_or(BatchLaw::Throughput);
            cfg.emeans_u = emeans_u;
            cfg.emeans_lower_factor = emeans_lower_factor;
            cfg.emeans_upper_factor = emeans_upper_factor;
            cfg.root_overlap_mode =
                RootOverlapMode::from_name(&root_overlap_mode).unwrap_or(RootOverlapMode::Margin);
            cfg.target_root_overlap = target_root_overlap;
            cfg.cold_branch_center_alpha = branch_center_alpha;
            cfg.sparse_scalpel_mode =
                SparseScalpelMode::from_name(&scalpel_mode).unwrap_or(SparseScalpelMode::None);
            cfg.sparse_local_idf_gamma = scalpel_gamma;
            cfg.sparse_branch_proto_mode =
                SparseProtoMode::from_name(&sparse_proto_mode).unwrap_or(SparseProtoMode::Mean);
            cfg.use_sparse_leaf_rescue = use_sparse_leaf_rescue;
            cfg.seed = seed;

            let t0 = Instant::now();
            let mut engine = HtMemEngine::new(cfg).fit_index(&doc_embs, n_docs, dim)?;
            let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let mut sparse_attach_ms = 0.0;
            if let Some(sp_path) = sparse_docs {
                let sp = read_csr_bin(&sp_path)?;
                let ts = Instant::now();
                engine.attach_sparse_keys(sp)?;
                sparse_attach_ms = ts.elapsed().as_secs_f64() * 1000.0;
            }
            engine.save(&out)?;
            let report = BuildOutput {
                build_ms,
                sparse_attach_ms,
                stats: engine.structural_stats(),
            };
            println!("{}", serde_json::to_string(&report).unwrap());
        }
        Command::Query {
            index,
            queries,
            sparse_queries,
            encoded_queries,
            out,
            mode,
            beams,
            top_k,
            alpha_route,
            alpha_score,
            branch_center_alpha,
            use_branch_rescue,
            use_leaf_rescue,
            warmup,
            repeats,
            threads,
        } => {
            configure_threads(threads);
            let engine = HtMemEngine::load(&index)?;
            let beam_vec = parse_beams(&beams);
            let eff_reps = repeats.max(1);

            let (results, elapsed_ms, n_q) = match mode.as_str() {
                "dense" => {
                    let q_path = queries.expect("--queries required for dense mode");
                    let (q_embs, n_q, dim) = read_f32_matrix_bin(&q_path)?;
                    for _ in 0..warmup {
                        let _ = engine.index.search_packed_cold_single(
                            &q_embs[0..dim],
                            beam_vec.as_deref(),
                            top_k,
                            branch_center_alpha,
                        )?;
                    }
                    let mut last_res = Vec::new();
                    let t0 = Instant::now();
                    for _ in 0..eff_reps {
                        if threads <= 1 {
                            last_res = (0..n_q)
                                .map(|qi| {
                                    engine.index.search_packed_cold_single(
                                        &q_embs[qi * dim..(qi + 1) * dim],
                                        beam_vec.as_deref(),
                                        top_k,
                                        branch_center_alpha,
                                    )
                                })
                                .collect::<ht_mem::Result<Vec<_>>>()?;
                        } else {
                            last_res = (0..n_q)
                                .into_par_iter()
                                .map(|qi| {
                                    engine.index.search_packed_cold_single(
                                        &q_embs[qi * dim..(qi + 1) * dim],
                                        beam_vec.as_deref(),
                                        top_k,
                                        branch_center_alpha,
                                    )
                                })
                                .collect::<ht_mem::Result<Vec<_>>>()?;
                        }
                    }
                    let ms = t0.elapsed().as_secs_f64() * 1000.0 / (eff_reps as f64);
                    (last_res, ms, n_q)
                }
                "dual" => {
                    let q_path = queries.expect("--queries required for dual mode");
                    let sp_path = sparse_queries.expect("--sparse-queries required for dual mode");
                    let (q_embs, n_q, dim) = read_f32_matrix_bin(&q_path)?;
                    let q_sp = read_csr_bin(&sp_path)?;
                    let ar = alpha_route.unwrap_or(engine.index.cfg.cold_alpha_route);
                    let a_s = alpha_score.unwrap_or(engine.index.cfg.cold_alpha_score);
                    let ubr = use_branch_rescue.unwrap_or(engine.index.cfg.use_sparse_branch_rescue);
                    let ulr = use_leaf_rescue.unwrap_or(engine.index.cfg.use_sparse_leaf_rescue);
                    let beam_pair = beam_vec.as_ref().and_then(|v| {
                        if v.len() >= 2 {
                            Some((v[0], v[1]))
                        } else {
                            None
                        }
                    });

                    let mut warm_buf = vec![0.0f32; engine.index.sparse_vocab_dim];
                    for _ in 0..warmup {
                        let (qc, qv) = q_sp.row_slice(0);
                        let _ = engine.index.search_packed_cold_dual_single(
                            &q_embs[0..dim],
                            qc,
                            qv,
                            ar,
                            a_s,
                            ubr,
                            ulr,
                            beam_pair,
                            top_k,
                            branch_center_alpha,
                            Some(&mut warm_buf),
                        )?;
                    }
                    let mut last_res = Vec::new();
                    let t0 = Instant::now();
                    for _ in 0..eff_reps {
                        if threads <= 1 {
                            let mut buf = vec![0.0f32; engine.index.sparse_vocab_dim];
                            last_res = (0..n_q)
                                .map(|qi| {
                                    let (qc, qv) = q_sp.row_slice(qi);
                                    engine.index.search_packed_cold_dual_single(
                                        &q_embs[qi * dim..(qi + 1) * dim],
                                        qc,
                                        qv,
                                        ar,
                                        a_s,
                                        ubr,
                                        ulr,
                                        beam_pair,
                                        top_k,
                                        branch_center_alpha,
                                        Some(&mut buf),
                                    )
                                })
                                .collect::<ht_mem::Result<Vec<_>>>()?;
                        } else {
                            last_res = (0..n_q)
                                .into_par_iter()
                                .map_init(
                                    || vec![0.0f32; engine.index.sparse_vocab_dim],
                                    |buf, qi| {
                                        let (qc, qv) = q_sp.row_slice(qi);
                                        engine.index.search_packed_cold_dual_single(
                                            &q_embs[qi * dim..(qi + 1) * dim],
                                            qc,
                                            qv,
                                            ar,
                                            a_s,
                                            ubr,
                                            ulr,
                                            beam_pair,
                                            top_k,
                                            branch_center_alpha,
                                            Some(buf),
                                        )
                                    },
                                )
                                .collect::<ht_mem::Result<Vec<_>>>()?;
                        }
                    }
                    let ms = t0.elapsed().as_secs_f64() * 1000.0 / (eff_reps as f64);
                    (last_res, ms, n_q)
                }
                "neural" => {
                    let eq_path = encoded_queries.expect("--encoded-queries required for neural mode");
                    let (n_q, seq_len, dim, cls_norm, h_tok, raw_mask) =
                        read_encoded_queries_bin(&eq_path)?;
                    let q_sp = match sparse_queries {
                        Some(p) => Some(read_csr_bin(&p)?),
                        None => None,
                    };
                    let (kb, kl) = match beam_vec.as_ref() {
                        Some(v) if v.len() >= 2 => (v[0], v[1]),
                        _ => (8, 28),
                    };
                    for _ in 0..warmup {
                        let sp_row = q_sp.as_ref().map(|s| s.row_slice(0));
                        let _ = engine.search_text_encoded(
                            &cls_norm[0..dim],
                            Some((&h_tok[0..seq_len * dim], seq_len)),
                            Some(&raw_mask[0..seq_len]),
                            sp_row,
                            kb,
                            kl,
                            top_k,
                        )?;
                    }
                    let mut last_res = Vec::new();
                    let t0 = Instant::now();
                    for _ in 0..eff_reps {
                        if threads <= 1 {
                            last_res = (0..n_q)
                                .map(|qi| {
                                    let sp_row = q_sp.as_ref().map(|s| s.row_slice(qi));
                                    engine.search_text_encoded(
                                        &cls_norm[qi * dim..(qi + 1) * dim],
                                        Some((
                                            &h_tok[qi * seq_len * dim..(qi + 1) * seq_len * dim],
                                            seq_len,
                                        )),
                                        Some(&raw_mask[qi * seq_len..(qi + 1) * seq_len]),
                                        sp_row,
                                        kb,
                                        kl,
                                        top_k,
                                    )
                                })
                                .collect::<ht_mem::Result<Vec<_>>>()?;
                        } else {
                            last_res = (0..n_q)
                                .into_par_iter()
                                .map(|qi| {
                                    let sp_row = q_sp.as_ref().map(|s| s.row_slice(qi));
                                    engine.search_text_encoded(
                                        &cls_norm[qi * dim..(qi + 1) * dim],
                                        Some((
                                            &h_tok[qi * seq_len * dim..(qi + 1) * seq_len * dim],
                                            seq_len,
                                        )),
                                        Some(&raw_mask[qi * seq_len..(qi + 1) * seq_len]),
                                        sp_row,
                                        kb,
                                        kl,
                                        top_k,
                                    )
                                })
                                .collect::<ht_mem::Result<Vec<_>>>()?;
                        }
                    }
                    let ms = t0.elapsed().as_secs_f64() * 1000.0 / (eff_reps as f64);
                    (last_res, ms, n_q)
                }
                other => {
                    return Err(ht_mem::HtMemError::InvalidArgument(format!(
                        "unknown mode {other}"
                    )))
                }
            };

            if let Some(out_path) = out {
                write_search_results_bin(&out_path, &results)?;
            }
            let mean_act = results.iter().map(|r| r.active_pct as f64).sum::<f64>()
                / (n_q.max(1) as f64);
            let mean_lat = elapsed_ms / (n_q.max(1) as f64);
            let qps = if elapsed_ms > 0.0 {
                (n_q as f64) / (elapsed_ms / 1000.0)
            } else {
                0.0
            };
            let report = QueryOutput {
                mode,
                n_queries: n_q,
                threads,
                mean_latency_ms: mean_lat,
                qps,
                mean_active_pct: mean_act,
            };
            println!("{}", serde_json::to_string(&report).unwrap());
        }
        #[cfg(feature = "candle")]
        Command::SearchBundle {
            bundle,
            query,
            queries_file,
            jsonl,
            out,
            beams,
            top_k,
            batch_size,
            device,
            warmup,
            repeats,
            threads,
        } => {
            configure_threads(threads);
            let dev_kind = CandleDeviceKind::from_name(&device)?;
            let runtime = open_bundle_runtime(&bundle, dev_kind)?;
            let beam_vec = parse_beams(&beams);
            let dev_label = runtime.dense_encoder().device_label().to_string();

            if jsonl {
                let stdin = io::stdin();
                let mut stdout = io::stdout();
                for line_res in stdin.lock().lines() {
                    let line = line_res?;
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let (q_text, req_top_k, req_beams) = if trimmed.starts_with('{') {
                        let req: JsonlRequest = serde_json::from_str(trimmed).map_err(|e| {
                            ht_mem::HtMemError::Format(format!("invalid jsonl request: {e}"))
                        })?;
                        (req.query, req.top_k.unwrap_or(top_k), req.beams)
                    } else {
                        (trimmed.to_string(), top_k, None)
                    };
                    let eff_beams = req_beams.as_deref().or(beam_vec.as_deref());
                    let t0 = Instant::now();
                    let result = runtime.search_text_with_beams(&q_text, eff_beams, req_top_k)?;
                    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let resp = JsonlResponse {
                        query: q_text,
                        latency_ms,
                        result,
                    };
                    writeln!(stdout, "{}", serde_json::to_string(&resp).unwrap())?;
                    stdout.flush()?;
                }
            } else if let Some(q_text) = query {
                let t0 = Instant::now();
                let result = runtime.search_text_with_beams(&q_text, beam_vec.as_deref(), top_k)?;
                let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let report = BundleSingleQueryOutput {
                    query: q_text,
                    device: dev_label,
                    latency_ms,
                    active_pct: result.active_pct,
                    hits: result.hits,
                };
                println!("{}", serde_json::to_string(&report).unwrap());
            } else if let Some(q_file) = queries_file {
                let raw = fs::read_to_string(&q_file)?;
                let queries: Vec<String> = raw
                    .lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .collect();
                if queries.is_empty() {
                    return Err(ht_mem::HtMemError::InvalidArgument(
                        "queries-file contains no non-empty lines".to_string(),
                    ));
                }
                let q_refs: Vec<&str> = queries.iter().map(|s| s.as_str()).collect();
                for _ in 0..warmup {
                    let _ = runtime.search_text_with_beams(q_refs[0], beam_vec.as_deref(), top_k)?;
                }
                let eff_reps = repeats.max(1);
                let mut last_out = Vec::new();
                let t0 = Instant::now();
                for _ in 0..eff_reps {
                    last_out = runtime.search_text_batch(
                        &q_refs,
                        beam_vec.as_deref(),
                        top_k,
                        batch_size,
                    )?;
                }
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0 / (eff_reps as f64);
                let n_q = q_refs.len();
                let mean_act = last_out.iter().map(|r| r.active_pct as f64).sum::<f64>()
                    / (n_q.max(1) as f64);
                if let Some(out_path) = out {
                    let records: Vec<BundleQueryRecord> = queries
                        .iter()
                        .zip(last_out.into_iter())
                        .map(|(q, r)| BundleQueryRecord {
                            query: q.clone(),
                            active_pct: r.active_pct,
                            hits: r.hits,
                        })
                        .collect();
                    let json_out = serde_json::to_string(&records).map_err(|e| {
                        ht_mem::HtMemError::Format(format!("failed to serialize output: {e}"))
                    })?;
                    fs::write(&out_path, json_out)?;
                }
                let report = BundleBatchSummaryOutput {
                    mode: runtime.bundle().manifest.mode.clone(),
                    device: dev_label,
                    n_queries: n_q,
                    batch_size,
                    threads: if threads == 0 {
                        rayon::current_num_threads()
                    } else {
                        threads
                    },
                    mean_latency_ms: elapsed_ms / (n_q.max(1) as f64),
                    qps: if elapsed_ms > 0.0 {
                        (n_q as f64) / (elapsed_ms / 1000.0)
                    } else {
                        0.0
                    },
                    mean_active_pct: mean_act,
                };
                println!("{}", serde_json::to_string(&report).unwrap());
            } else {
                return Err(ht_mem::HtMemError::InvalidArgument(
                    "specify --query, --queries-file, or --jsonl".to_string(),
                ));
            }
        }
        Command::Inspect { index } => {
            if index.is_dir() {
                let bundle = HtMemBundle::load(&index)?;
                let report = BundleInspectOutput {
                    stats: bundle.engine.structural_stats(),
                    manifest: bundle.manifest,
                };
                println!("{}", serde_json::to_string(&report).unwrap());
            } else {
                let engine = HtMemEngine::load(&index)?;
                println!("{}", serde_json::to_string(&engine.structural_stats()).unwrap());
            }
        }
    }
    Ok(())
}
