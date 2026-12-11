use ht_mem::{
    assert_zero_leakage, compute_informative_fraction, l2_normalize_rows, l2_normalize_vec,
    CrossAttnModelWeights, CsrMatrix, DenseQueryEncoder, EncodedQuery, HtMemBundle, HtMemConfig,
    HtMemEngine, HtMemRuntime, ModalityGateWeights, PartitionerMode, PolyTreeModelWeights,
    ResidualMlpWeights, Result as HtResult, RootOverlapMode, SparseQuery, SparseQueryEncoder,
    SparseScalpelMode, TextTreeModelWeights,
};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::HashSet;

fn make_clustered_corpus(n_docs: usize, dim: usize, n_clusters: usize, seed: u64) -> (Vec<f32>, Vec<usize>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut centers = vec![0.0f32; n_clusters * dim];
    for v in centers.iter_mut() {
        *v = rng.gen_range(-1.0..1.0);
    }
    let centers = l2_normalize_rows(&centers, n_clusters, dim, 1e-12);
    let mut embs = vec![0.0f32; n_docs * dim];
    let mut labels = vec![0usize; n_docs];
    for i in 0..n_docs {
        let c = i % n_clusters;
        labels[i] = c;
        for d in 0..dim {
            embs[i * dim + d] = centers[c * dim + d] + 0.28 * rng.gen_range(-1.0..1.0);
        }
    }
    (l2_normalize_rows(&embs, n_docs, dim, 1e-12), labels)
}

fn make_sparse_for_labels(labels: &[usize], vocab: usize, seed: u64) -> CsrMatrix {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n_c = labels.iter().copied().max().unwrap_or(0) + 1;
    let stride = ((vocab - 32) / n_c).max(8);
    let mut rows: Vec<Vec<(u32, f32)>> = Vec::with_capacity(labels.len());
    for &c in labels {
        let lo = (c * stride) % (vocab - 16).max(1);
        let mut map = std::collections::HashMap::<u32, f32>::new();
        for col in lo..(lo + 12).min(vocab) {
            map.insert(col as u32, rng.gen_range(0.5..2.0));
        }
        let mut picked = HashSet::new();
        while picked.len() < 8 {
            let col = rng.gen_range(0..vocab) as u32;
            if picked.insert(col) {
                *map.entry(col).or_insert(0.0) += rng.gen_range(0.8..2.5);
            }
        }
        rows.push(map.into_iter().collect());
    }
    CsrMatrix::from_rows(vocab, &rows)
}

#[test]
fn test_depth2_and_depth3_cold_search() {
    let (embs, _) = make_clustered_corpus(320, 64, 8, 7);
    for depth in [2usize, 3usize] {
        let mut cfg = HtMemConfig::default();
        cfg.depth = depth;
        cfg.n_branches = 8;
        cfg.max_leaf_docs = 24;
        let eng = HtMemEngine::new(cfg).fit_index(&embs, 320, 64).unwrap();
        let res = eng.search(&embs[10 * 64..11 * 64], None, 5).unwrap();
        assert_eq!(res.doc_ids[0], 10);
        assert!(res.scores[0] >= *res.scores.last().unwrap());
        assert!(res.active_pct > 0.0 && res.active_pct <= 100.0);
    }
}

#[test]
fn test_auto_tiered_emeans_and_all_partitioner_modes() {
    let (embs, _) = make_clustered_corpus(320, 48, 8, 91);

    let mut cfg_small = HtMemConfig::default();
    cfg_small.n_branches = 8;
    cfg_small.max_leaf_docs = 24;
    cfg_small.partitioner = PartitionerMode::Auto;
    cfg_small.emeans_min_n = 4096;
    let eng_small = HtMemEngine::new(cfg_small).fit_index(&embs, 320, 48).unwrap();
    assert_eq!(eng_small.index.root_partitioner_used, "balanced_kmeans");

    let mut cfg_auto_em = HtMemConfig::default();
    cfg_auto_em.n_branches = 8;
    cfg_auto_em.max_leaf_docs = 24;
    cfg_auto_em.partitioner = PartitionerMode::Auto;
    cfg_auto_em.emeans_min_n = 200;
    cfg_auto_em.emeans_nepochs = 3.0;
    let eng_em = HtMemEngine::new(cfg_auto_em).fit_index(&embs, 320, 48).unwrap();
    assert_eq!(eng_em.index.root_partitioner_used, "emeans_softband:rust");
    let res = eng_em.search(&embs[15 * 48..16 * 48], Some(&[6, 16]), 5).unwrap();
    assert_eq!(res.doc_ids[0], 15);

    let tmp_path = std::env::temp_dir().join("htmem_rust_test_v42.htmm");
    eng_em.save(&tmp_path).unwrap();
    let reloaded = HtMemEngine::load(&tmp_path).unwrap();
    let _ = std::fs::remove_file(&tmp_path);
    assert_eq!(reloaded.index.root_partitioner_used, "emeans_softband:rust");
    let res_r = reloaded.search(&embs[15 * 48..16 * 48], Some(&[6, 16]), 5).unwrap();
    assert_eq!(res.doc_ids, res_r.doc_ids);
    for (a, b) in res.scores.iter().zip(res_r.scores.iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    for (mode, expected) in [
        (PartitionerMode::EmeansStrict, "emeans_strict:rust"),
        (PartitionerMode::EmeansSpherical, "emeans_spherical:rust"),
        (PartitionerMode::HybridEmeans, "hybrid_emeans:rust"),
        (PartitionerMode::BalancedKmeans, "balanced_kmeans"),
        (PartitionerMode::Lloyd, "lloyd"),
    ] {
        let mut cfg = HtMemConfig::default();
        cfg.n_branches = 8;
        cfg.max_leaf_docs = 24;
        cfg.partitioner = mode;
        cfg.emeans_nepochs = 2.0;
        let eng = HtMemEngine::new(cfg).fit_index(&embs, 320, 48).unwrap();
        assert_eq!(eng.index.root_partitioner_used, expected);
        let covered: HashSet<i32> = eng
            .index
            .leaf_doc_lists
            .iter()
            .flat_map(|v| v.iter().copied())
            .collect();
        assert_eq!(covered.len(), 320);
        let r = eng.search(&embs[22 * 48..23 * 48], Some(&[6, 16]), 5).unwrap();
        assert_eq!(r.doc_ids[0], 22);
    }
}

#[test]
fn test_dual_modal_scalpels_and_symmetric_branch_centering() {
    let (embs, labels) = make_clustered_corpus(200, 48, 6, 61);
    let d_sp = make_sparse_for_labels(&labels, 256, 62);

    for (mode, gam) in [
        (SparseScalpelMode::None, 0.0),
        (SparseScalpelMode::Residual, 0.25),
        (SparseScalpelMode::LocalIdf, 0.50),
        (SparseScalpelMode::LocalIdfLift, 0.50),
    ] {
        let mut cfg = HtMemConfig::default();
        cfg.n_branches = 6;
        cfg.max_leaf_docs = 24;
        cfg.cold_branch_center_alpha = 0.35;
        cfg.sparse_scalpel_mode = mode;
        cfg.sparse_local_idf_gamma = gam;
        cfg.use_sparse_branch_rescue = true;
        let eng = HtMemEngine::new(cfg)
            .fit_index_with_sparse(&embs, 200, 48, d_sp.clone())
            .unwrap();
        let (qc, qv) = d_sp.row_slice(17);
        let res = eng
            .search_dual(&embs[17 * 48..18 * 48], qc, qv, Some((4, 10)), 5)
            .unwrap();
        assert_eq!(res.doc_ids[0], 17);
        assert!(res.scores.iter().all(|s| s.is_finite()));

        let res_dn = eng.search(&embs[17 * 48..18 * 48], Some(&[4, 10]), 5).unwrap();
        assert_eq!(res_dn.doc_ids[0], 17);
    }
}

#[test]
fn test_online_add_and_dynamic_branch_creation() {
    let mut rng = ChaCha8Rng::seed_from_u64(51);
    let dim = 64usize;
    let mut old_centers = vec![0.0f32; 4 * dim];
    for i in 0..4 {
        for d in (i * 8)..((i + 1) * 8) {
            old_centers[i * dim + d] = 1.0;
        }
    }
    let old_centers = l2_normalize_rows(&old_centers, 4, dim, 1e-12);
    let mut old_embs = vec![0.0f32; 160 * dim];
    for i in 0..160 {
        let c = i % 4;
        for d in 0..dim {
            old_embs[i * dim + d] = old_centers[c * dim + d] + 0.12 * rng.gen_range(-1.0..1.0);
        }
    }
    let old_embs = l2_normalize_rows(&old_embs, 160, dim, 1e-12);

    let mut novel_center = vec![0.0f32; dim];
    for d in 48..64 {
        novel_center[d] = 1.0;
    }
    let novel_center = l2_normalize_vec(&novel_center, 1e-12);
    let mut novel_embs = vec![0.0f32; 60 * dim];
    for i in 0..60 {
        for d in 0..dim {
            novel_embs[i * dim + d] = novel_center[d] + 0.10 * rng.gen_range(-1.0..1.0);
        }
    }
    let novel_embs = l2_normalize_rows(&novel_embs, 60, dim, 1e-12);

    let mut cfg = HtMemConfig::default();
    cfg.n_branches = 4;
    cfg.max_leaf_docs = 16;
    cfg.root_overlap_mode = RootOverlapMode::None;
    cfg.free_slot_leaf_fill = false;
    cfg.enable_dynamic_branches = true;
    cfg.dynamic_novel_quantile = 0.20;
    cfg.dynamic_min_branch_docs = 32;
    let mut eng = HtMemEngine::new(cfg).fit_index(&old_embs, 160, dim).unwrap();
    let branches_before = eng.index.n_branches_actual;

    let rep = eng.add_documents(&novel_embs, 60, None, false).unwrap();
    assert!(rep.branches_spawned > 0);
    assert!(eng.index.n_branches_actual > branches_before);
    assert_eq!(eng.index.n_docs, 220);

    let r_old = eng.search(&old_embs[12 * dim..13 * dim], Some(&[4, 12]), 5).unwrap();
    assert_eq!(r_old.doc_ids[0], 12);
    let r_new = eng.search(&novel_embs[5 * dim..6 * dim], Some(&[4, 12]), 5).unwrap();
    assert_eq!(r_new.doc_ids[0], 165);
}

#[test]
fn test_hygiene_and_zero_leakage() {
    assert_eq!(compute_informative_fraction::<&str>(&[], 80), 0.0);
    let long_a = "A".repeat(120);
    let long_b = format!("   {}   ", "B".repeat(85));
    let docs = vec!["Short", long_a.as_str(), long_b.as_str(), "Tiny", "Stub"];
    assert!((compute_informative_fraction(&docs, 80) - 0.40).abs() < 1e-6);

    assert!(assert_zero_leakage(&["q1", "q2"], &["Hello", "World"], &["q3"], &["Third"], None, None).is_ok());
    assert!(assert_zero_leakage(&["q1"], &["  hello "], &["q2"], &["Hello"], None, None).is_err());
}

struct LookupDenseEncoder {
    dim: usize,
    embs: Vec<f32>,
}

impl DenseQueryEncoder for LookupDenseEncoder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn encode_query(&self, query: &str) -> HtResult<EncodedQuery> {
        let idx: usize = query.parse().unwrap_or(0);
        let vec = self.embs[idx * self.dim..(idx + 1) * self.dim].to_vec();
        Ok(EncodedQuery::dense_only(vec))
    }
}

struct LookupSparseEncoder {
    csr: CsrMatrix,
}

impl SparseQueryEncoder for LookupSparseEncoder {
    fn encode_sparse_query(&self, query: &str) -> HtResult<SparseQuery> {
        let idx: usize = query.parse().unwrap_or(0);
        let (cols, vals) = self.csr.row_slice(idx);
        Ok(SparseQuery::new(cols.to_vec(), vals.to_vec()))
    }
}

#[test]
fn test_bundle_save_load_and_runtime_traits() {
    let (embs, labels) = make_clustered_corpus(160, 48, 6, 123);
    let d_sp = make_sparse_for_labels(&labels, 256, 124);
    let mut cfg = HtMemConfig::default();
    cfg.n_branches = 6;
    cfg.max_leaf_docs = 24;
    cfg.cold_alpha_score = 0.35;
    let eng = HtMemEngine::new(cfg)
        .fit_index_with_sparse(&embs, 160, 48, d_sp.clone())
        .unwrap();
    let doc_ids: Vec<String> = (0..160).map(|i| format!("corpus-doc-{i:04}")).collect();
    let mut bundle = HtMemBundle::from_engine(eng, doc_ids, "dual_cold").unwrap();

    let tmp_dir = std::env::temp_dir().join("htmem_bundle_trait_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    bundle.save(&tmp_dir).unwrap();

    let loaded = HtMemBundle::load(&tmp_dir).unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);
    assert_eq!(loaded.manifest.n_docs, 160);
    assert_eq!(loaded.doc_id(25), Some("corpus-doc-0025"));

    let dense_enc = LookupDenseEncoder {
        dim: 48,
        embs: embs.clone(),
    };
    let sparse_enc = LookupSparseEncoder { csr: d_sp.clone() };
    let mut rt = HtMemRuntime::with_sparse(loaded, dense_enc, sparse_enc).unwrap();

    let out = rt.search_text("25", 5).unwrap();
    assert_eq!(out.hits[0].doc_id, "corpus-doc-0025");
    assert_eq!(out.hits[0].internal_id, 25);

    let batch_out = rt.search_text_batch(&["7", "25", "111"], None, 5, 2).unwrap();
    assert_eq!(batch_out.len(), 3);
    assert_eq!(batch_out[0].hits[0].doc_id, "corpus-doc-0007");
    assert_eq!(batch_out[1].hits[0].doc_id, "corpus-doc-0025");
    assert_eq!(batch_out[2].hits[0].doc_id, "corpus-doc-0111");

    let new_vec = l2_normalize_vec(&embs[0..48], 1e-12);
    let new_id = rt
        .add_document_with_id("corpus-doc-new", &new_vec, None)
        .unwrap();
    assert_eq!(new_id, 160);
    assert_eq!(rt.bundle().doc_id(160), Some("corpus-doc-new"));
}

struct TokenLookupDenseEncoder {
    dim: usize,
    seq_len: usize,
    embs: Vec<f32>,
}

impl DenseQueryEncoder for TokenLookupDenseEncoder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn encode_query(&self, query: &str) -> HtResult<EncodedQuery> {
        let idx: usize = query.parse().unwrap_or(0);
        let cls = self.embs[idx * self.dim..(idx + 1) * self.dim].to_vec();
        let mut h_tok = Vec::with_capacity(self.seq_len * self.dim);
        for t in 0..self.seq_len {
            let scale = 1.0 + 0.05 * (t as f32);
            for &v in &cls {
                h_tok.push(v * scale);
            }
        }
        let raw_mask = vec![true; self.seq_len];
        Ok(EncodedQuery::with_tokens(cls, h_tok, self.seq_len, raw_mask))
    }
}

#[test]
fn test_v50_polytree_snapshot_bundle_and_dual_runtime() {
    let dim = 48usize;
    let n_views = 32usize;
    let attn_dim = 64usize;
    let n_heads = 4usize;
    let (embs, labels) = make_clustered_corpus(180, dim, 6, 303);
    let d_sp = make_sparse_for_labels(&labels, 256, 304);

    let mut cfg = HtMemConfig::default();
    cfg.n_branches = 6;
    cfg.max_leaf_docs = 24;
    cfg.sparse_scalpel_mode = SparseScalpelMode::LocalIdfLift;
    cfg.sparse_local_idf_gamma = 0.50;
    cfg.use_sparse_branch_rescue = true;
    cfg.use_sparse_leaf_rescue = true;

    let mut eng = HtMemEngine::new(cfg)
        .fit_index_with_sparse(&embs, 180, dim, d_sp.clone())
        .unwrap();

    let mut rng = ChaCha8Rng::seed_from_u64(404);
    let mut rand_vec = |len: usize, scale: f32| -> Vec<f32> {
        (0..len).map(|_| rng.gen_range(-scale..scale)).collect()
    };

    let gate = ModalityGateWeights {
        dim,
        gate_hidden: 16,
        use_adaptive: true,
        base_logits: [-0.4, -0.2],
        fc_dn_w: rand_vec(16 * dim, 0.08),
        fc_dn_b: vec![0.0; 16],
        fc_stats_w: rand_vec(16 * 7, 0.12),
        fc_stats_b: vec![0.0; 16],
        ln_w: vec![1.0; 32],
        ln_b: vec![0.0; 32],
        fc_out_w: rand_vec(2 * 32, 0.10),
    };

    let pt = PolyTreeModelWeights {
        dim,
        n_views,
        attn_dim,
        n_heads,
        prefix_tokens: 0,
        use_sparse_branch_rescue: true,
        use_sparse_leaf_rescue: true,
        out_max_norm: 0.85,
        delta_max_norm: 0.65,
        route_bonus: 0.0,
        code_scale: 0.65,
        log_poly_beta: 10.0f32.ln(),
        log_temp: 18.0f32.ln(),
        route_cls_alpha: -20.0,
        log_temp_route: 3.5f32.ln(),
        log_temp_joint: 3.5f32.ln(),
        codes: rand_vec(n_views * dim, 0.08),
        code_norm_w: vec![1.0; dim],
        code_norm_b: vec![0.0; dim],
        tok_norm_w: vec![1.0; dim],
        tok_norm_b: vec![0.0; dim],
        w_q: rand_vec(attn_dim * dim, 0.08),
        w_k: rand_vec(attn_dim * dim, 0.08),
        w_v: rand_vec(attn_dim * dim, 0.08),
        w_o: rand_vec(dim * attn_dim, 0.08),
        modality_gate: Some(gate),
    };

    let q_idx = 29usize;
    let q_cls = &embs[q_idx * dim..(q_idx + 1) * dim];
    let seq_len = 6usize;
    let mut h_tok = Vec::with_capacity(seq_len * dim);
    for t in 0..seq_len {
        let s = 1.0 + 0.05 * (t as f32);
        for &v in q_cls {
            h_tok.push(v * s);
        }
    }
    let raw_mask = vec![true; seq_len];

    let views = pt.encode_views(q_cls, Some((&h_tok, seq_len)), Some(&raw_mask));
    assert_eq!(views.len(), n_views * dim);
    for m in 0..n_views {
        let v = &views[m * dim..(m + 1) * dim];
        let nrm: f32 = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
        assert!((nrm - 1.0).abs() < 1e-4);
    }

    eng.text_model = Some(TextTreeModelWeights::PolyTree(pt));
    let (qc, qv) = d_sp.row_slice(q_idx);
    let res_pure = eng
        .search_text_encoded(q_cls, Some((&h_tok, seq_len)), Some(&raw_mask), None, 4, 12, 10)
        .unwrap();
    assert_eq!(res_pure.doc_ids[0], q_idx as i32);
    let res_dual = eng
        .search_text_encoded(
            q_cls,
            Some((&h_tok, seq_len)),
            Some(&raw_mask),
            Some((qc, qv)),
            4,
            12,
            10,
        )
        .unwrap();
    assert_eq!(res_dual.doc_ids[0], q_idx as i32);

    let tmp_htmm = std::env::temp_dir().join("htmem_v50_polytree_test.htmm");
    eng.save(&tmp_htmm).unwrap();
    let reloaded = HtMemEngine::load(&tmp_htmm).unwrap();
    let _ = std::fs::remove_file(&tmp_htmm);
    assert_eq!(reloaded.text_model.as_ref().unwrap().head_type(), "polytree");

    let res_pure_r = reloaded
        .search_text_encoded(q_cls, Some((&h_tok, seq_len)), Some(&raw_mask), None, 4, 12, 10)
        .unwrap();
    assert_eq!(res_pure.doc_ids, res_pure_r.doc_ids);
    for (a, b) in res_pure.scores.iter().zip(res_pure_r.scores.iter()) {
        assert!((a - b).abs() < 1e-6);
    }
    let res_dual_r = reloaded
        .search_text_encoded(
            q_cls,
            Some((&h_tok, seq_len)),
            Some(&raw_mask),
            Some((qc, qv)),
            4,
            12,
            10,
        )
        .unwrap();
    assert_eq!(res_dual.doc_ids, res_dual_r.doc_ids);
    for (a, b) in res_dual.scores.iter().zip(res_dual_r.scores.iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    let doc_ids: Vec<String> = (0..180).map(|i| format!("pt-doc-{i:04}")).collect();
    let mut bundle = HtMemBundle::from_engine(reloaded, doc_ids, "dual_text_e2e").unwrap();
    assert_eq!(bundle.manifest.head_type.as_deref(), Some("polytree"));
    let tmp_bundle = std::env::temp_dir().join("htmem_v50_polytree_bundle");
    let _ = std::fs::remove_dir_all(&tmp_bundle);
    bundle.save(&tmp_bundle).unwrap();
    let loaded_bundle = HtMemBundle::load(&tmp_bundle).unwrap();
    let _ = std::fs::remove_dir_all(&tmp_bundle);
    assert_eq!(loaded_bundle.manifest.head_type.as_deref(), Some("polytree"));

    let dense_enc = TokenLookupDenseEncoder {
        dim,
        seq_len,
        embs: embs.clone(),
    };
    let sparse_enc = LookupSparseEncoder { csr: d_sp.clone() };
    let rt = HtMemRuntime::with_sparse(loaded_bundle, dense_enc, sparse_enc).unwrap();
    let out = rt.search_text("29", 5).unwrap();
    assert_eq!(out.hits[0].doc_id, "pt-doc-0029");
    assert_eq!(out.hits[0].internal_id, 29);

    let mut cfg_ca = HtMemConfig::default();
    cfg_ca.n_branches = 6;
    cfg_ca.max_leaf_docs = 24;
    let mut eng_ca = HtMemEngine::new(cfg_ca).fit_index(&embs, 180, dim).unwrap();
    eng_ca.text_model = Some(TextTreeModelWeights::CrossAttn(CrossAttnModelWeights {
        dim,
        use_leaf_token_routing: false,
        use_leaf_token_attn: false,
        use_sparse_branch_rescue: false,
        use_sparse_leaf_rescue: false,
        prefix_tokens: 0,
        root_expert: ResidualMlpWeights {
            dim,
            hidden: 16,
            max_norm: 0.5,
            fc1_w: vec![0.0; 16 * dim],
            fc2_w: vec![0.0; dim * 16],
        },
        token_cross_attn: None,
        modality_gate: None,
        log_temp: 18.0f32.ln(),
        path_weight: 0.18,
        qb_proto_route_w: 0.35,
        log_temp_route: 3.5f32.ln(),
        log_temp_joint: 3.5f32.ln(),
    }));
    let tmp_v1 = std::env::temp_dir().join("htmem_v50_cross_attn_compat.htmm");
    eng_ca.save(&tmp_v1).unwrap();
    let reloaded_ca = HtMemEngine::load(&tmp_v1).unwrap();
    let _ = std::fs::remove_file(&tmp_v1);
    assert_eq!(reloaded_ca.text_model.as_ref().unwrap().head_type(), "cross_attn");
    let res_ca = reloaded_ca
        .search_text_encoded(q_cls, None, None, None, 4, 12, 5)
        .unwrap();
    assert_eq!(res_ca.doc_ids[0], q_idx as i32);
}
