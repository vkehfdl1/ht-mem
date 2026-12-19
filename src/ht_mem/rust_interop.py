import json
import os
import struct
import numpy as np
from scipy import sparse
from .neural_modules import MultiViewTreeHead

HTMM_MAGIC = b"HTMM"
HTMM_VERSION = 1
HTMM_VERSION_V2 = 2
BUNDLE_FORMAT = "ht-mem-bundle"
BUNDLE_SCHEMA_VERSION = 1
HT_MEM_VERSION = "0.5.0"


def _write_u8(f, v: int):
    f.write(struct.pack("<B", int(v)))


def _write_u32(f, v: int):
    f.write(struct.pack("<I", int(v)))


def _write_u64(f, v: int):
    f.write(struct.pack("<Q", int(v)))


def _write_f32(f, v: float):
    f.write(struct.pack("<f", float(v)))


def _write_str(f, s: str):
    b = str(s).encode("utf-8")
    _write_u32(f, len(b))
    f.write(b)


def _write_f32_arr(f, arr: np.ndarray):
    a = np.ascontiguousarray(arr, dtype="<f4").ravel()
    _write_u64(f, a.size)
    f.write(a.tobytes())


def _write_i32_arr(f, arr: np.ndarray):
    a = np.ascontiguousarray(arr, dtype="<i4").ravel()
    _write_u64(f, a.size)
    f.write(a.tobytes())


def _write_u32_arr(f, arr: np.ndarray):
    a = np.ascontiguousarray(arr, dtype="<u4").ravel()
    _write_u64(f, a.size)
    f.write(a.tobytes())


def _write_u64_arr(f, arr: np.ndarray):
    a = np.ascontiguousarray(arr, dtype="<u8").ravel()
    _write_u64(f, a.size)
    f.write(a.tobytes())


def _write_bool_arr(f, arr: np.ndarray):
    a = np.ascontiguousarray(arr, dtype=np.uint8).ravel()
    _write_u64(f, a.size)
    f.write(a.tobytes())


def _write_csr_stream(f, mat: sparse.csr_matrix):
    m = mat.tocsr()
    m.sort_indices()
    _write_u64(f, m.shape[0])
    _write_u64(f, m.shape[1])
    _write_u64_arr(f, m.indptr)
    _write_u32_arr(f, m.indices)
    _write_f32_arr(f, m.data)


def write_f32_matrix_bin(path: str, mat: np.ndarray):
    a = np.ascontiguousarray(mat, dtype="<f4")
    if a.ndim == 1:
        a = a[None, :]
    with open(path, "wb") as f:
        _write_u64(f, a.shape[0])
        _write_u64(f, a.shape[1])
        f.write(a.tobytes())


def write_csr_bin(path: str, mat: sparse.csr_matrix):
    with open(path, "wb") as f:
        _write_csr_stream(f, mat)


def write_encoded_queries_bin(path: str, cls_norm: np.ndarray, h_tok: np.ndarray, raw_mask: np.ndarray):
    cls_a = np.ascontiguousarray(cls_norm, dtype="<f4")
    tok_a = np.ascontiguousarray(h_tok, dtype="<f4")
    msk_a = np.ascontiguousarray(raw_mask, dtype=np.uint8)
    n_q, seq_len, dim = tok_a.shape
    with open(path, "wb") as f:
        _write_u64(f, n_q)
        _write_u64(f, seq_len)
        _write_u64(f, dim)
        _write_f32_arr(f, cls_a)
        _write_f32_arr(f, tok_a)
        _write_bool_arr(f, msk_a)


def read_search_results_bin(path: str) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    ids_out: list[np.ndarray] = []
    scs_out: list[np.ndarray] = []
    act_out: list[float] = []
    with open(path, "rb") as f:
        n_q = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n_q):
            act = struct.unpack("<f", f.read(4))[0]
            n_ids = struct.unpack("<Q", f.read(8))[0]
            ids = np.frombuffer(f.read(n_ids * 4), dtype="<i4").copy()
            n_scs = struct.unpack("<Q", f.read(8))[0]
            scs = np.frombuffer(f.read(n_scs * 4), dtype="<f4").copy()
            ids_out.append(ids)
            scs_out.append(scs)
            act_out.append(float(act))
    return ids_out, scs_out, act_out


def _write_modality_gate(f, mg):
    if mg is not None:
        _write_u8(f, 1)
        _write_u32(f, mg.gate_hidden)
        _write_u8(f, 1 if mg.use_adaptive else 0)
        bl = mg.base_logits.detach().cpu().numpy()
        _write_f32(f, float(bl[0]))
        _write_f32(f, float(bl[1]))
        if mg.use_adaptive and mg.fc_out is not None:
            _write_f32_arr(f, mg.fc_dn.weight.detach().cpu().numpy())
            _write_f32_arr(f, mg.fc_dn.bias.detach().cpu().numpy())
            _write_f32_arr(f, mg.fc_stats.weight.detach().cpu().numpy())
            _write_f32_arr(f, mg.fc_stats.bias.detach().cpu().numpy())
            _write_f32_arr(f, mg.ln.weight.detach().cpu().numpy())
            _write_f32_arr(f, mg.ln.bias.detach().cpu().numpy())
            _write_f32_arr(f, mg.fc_out.weight.detach().cpu().numpy())
        else:
            for _ in range(7):
                _write_f32_arr(f, np.empty(0, dtype=np.float32))
    else:
        _write_u8(f, 0)


def export_engine_to_htmm(engine, path: str, prefix_tokens: int | None = None):
    idx = engine.index
    cfg = engine.cfg
    tm = engine.text_model
    is_polytree = isinstance(tm, MultiViewTreeHead)
    with open(path, "wb") as f:
        f.write(HTMM_MAGIC)
        _write_u32(f, HTMM_VERSION_V2 if is_polytree else HTMM_VERSION)

        _write_u32(f, idx.depth)
        _write_u32(f, idx.n_branches)
        _write_u32(f, idx.max_leaf_docs)
        _write_u8(f, 1 if idx.balanced else 0)
        _write_str(f, idx.partitioner)
        _write_u32(f, idx.emeans_min_n)
        _write_f32(f, idx.emeans_nepochs)
        _write_str(f, idx.emeans_batch_law)
        _write_f32(f, idx.emeans_u)
        _write_f32(f, idx.emeans_lower_factor)
        _write_f32(f, idx.emeans_upper_factor)
        _write_f32(f, idx.target_fill)
        _write_f32(f, idx.min_fill)
        _write_f32(f, idx.bias_margin_scale)
        _write_str(f, idx.root_overlap_mode)
        _write_f32(f, idx.target_root_overlap)
        _write_f32(f, idx.root_overlap_ratio)
        _write_u8(f, 1 if idx.free_slot_leaf_fill else 0)
        if idx.free_slot_tau_leaf is not None:
            _write_u8(f, 1)
            _write_f32(f, idx.free_slot_tau_leaf)
        else:
            _write_u8(f, 0)
        _write_f32(f, idx.cold_branch_center_alpha)
        _write_u32(f, idx.n_prototypes)
        _write_u8(f, 1 if idx.enable_dynamic_branches else 0)
        _write_f32(f, idx.dynamic_novel_quantile)
        _write_u32(f, idx.dynamic_min_branch_docs)
        _write_u32(f, idx.dynamic_target_branch_size)
        _write_u64(f, idx.seed)
        _write_f32(f, cfg.cold_alpha_route)
        _write_f32(f, cfg.cold_alpha_score)
        _write_u8(f, 1 if cfg.use_sparse_branch_rescue else 0)
        _write_u8(f, 1 if cfg.use_sparse_leaf_rescue else 0)

        _write_str(f, idx.root_partitioner_used)
        _write_u32(f, idx.n_docs)
        _write_u32(f, idx.dim)
        _write_u32(f, idx.n_branches_actual)
        _write_u32(f, idx.n_leaves_total)
        _write_u32(f, idx.total_leaf_entries)
        _write_u32(f, idx.max_slot)
        _write_u32(f, idx.max_leaves_per_branch)
        _write_f32(f, idx.novel_sim_threshold)
        _write_f32(f, idx.dynamic_min_coherence)

        _write_f32_arr(f, idx.doc_keys_np)
        _write_u32(f, len(idx.leaf_doc_lists))
        for arr in idx.leaf_doc_lists:
            _write_i32_arr(f, arr)
        _write_i32_arr(f, idx.leaf_branch_ids)
        _write_f32_arr(f, idx.root_protos_np)
        _write_bool_arr(f, idx.root_proto_mask_np)
        _write_f32_arr(f, idx.branch_summary_np)
        _write_f32_arr(
            f,
            idx.branch_leaf_centroids_np if idx.branch_leaf_centroids_np is not None else np.empty(0, dtype=np.float32),
        )
        _write_bool_arr(
            f,
            idx.branch_leaf_valid_np if idx.branch_leaf_valid_np is not None else np.empty(0, dtype=bool),
        )
        _write_i32_arr(
            f,
            idx.branch_leaf_global_np if idx.branch_leaf_global_np is not None else np.empty(0, dtype=np.int32),
        )

        _write_u32(f, len(idx.level_protos_np))
        for lp, lpm, lcids, lcm in zip(
            idx.level_protos_np,
            idx.level_proto_mask_np,
            idx.level_child_ids_np,
            idx.level_child_mask_np,
        ):
            n_p, max_c, p_cnt, dim = lp.shape
            _write_u32(f, n_p)
            _write_u32(f, max_c)
            _write_u32(f, p_cnt)
            _write_u32(f, dim)
            _write_f32_arr(f, lp)
            _write_bool_arr(f, lpm)
            _write_i32_arr(f, lcids)
            _write_bool_arr(f, lcm)

        _write_f32_arr(f, idx.leaf_keys_np)
        _write_i32_arr(f, idx.leaf_doc_ids_np)
        _write_bool_arr(f, idx.leaf_slot_mask_np)
        _write_f32_arr(f, idx.leaf_centroids_flat_np)

        if idx.has_sparse and idx.doc_sparse_csr is not None:
            _write_u8(f, 1)
            _write_str(f, idx.sparse_scalpel_mode)
            _write_f32(f, idx.sparse_local_idf_gamma)
            _write_str(f, idx.sparse_branch_proto_mode)
            _write_u32(f, idx.sparse_branch_topk)
            _write_u32(f, idx.sparse_leaf_topk)
            _write_u8(f, 1 if idx.sparse_build_leaf_protos else 0)
            _write_csr_stream(f, idx.doc_sparse_csr)
        else:
            _write_u8(f, 0)

        if tm is not None:
            eff_prefix = (
                int(prefix_tokens)
                if prefix_tokens is not None
                else (int(engine.lora_encoder.prefix_tokens) if engine.lora_encoder is not None else 0)
            )
            if is_polytree:
                _write_u8(f, 2)
                _write_u32(f, tm.dim)
                _write_u32(f, tm.n_views)
                _write_u32(f, tm.attn_dim)
                _write_u32(f, tm.n_heads)
                _write_u32(f, eff_prefix)
                _write_u8(f, 1 if cfg.use_sparse_branch_rescue else 0)
                _write_u8(f, 1 if cfg.use_sparse_leaf_rescue else 0)
                _write_f32(f, tm.out_max_norm)
                _write_f32(f, tm.delta_max_norm)
                _write_f32(f, cfg.poly_route_bonus)
                _write_f32(f, float(tm.code_scale.detach().cpu().item()))
                _write_f32(f, float(tm.log_poly_beta.detach().cpu().item()))
                _write_f32(f, float(tm.log_temp.detach().cpu().item()))
                _write_f32(f, float(tm.route_cls_alpha.detach().cpu().item()))
                _write_f32(
                    f,
                    float(tm.log_temp_route.detach().cpu().item()) if tm.log_temp_route is not None else 1.252763,
                )
                _write_f32(
                    f,
                    float(tm.log_temp_joint.detach().cpu().item()) if tm.log_temp_joint is not None else 1.252763,
                )
                _write_f32_arr(f, tm.codes.detach().cpu().numpy())
                _write_f32_arr(f, tm.code_norm.weight.detach().cpu().numpy())
                _write_f32_arr(f, tm.code_norm.bias.detach().cpu().numpy())
                _write_f32_arr(f, tm.tok_norm.weight.detach().cpu().numpy())
                _write_f32_arr(f, tm.tok_norm.bias.detach().cpu().numpy())
                _write_f32_arr(f, tm.w_q.weight.detach().cpu().numpy())
                _write_f32_arr(f, tm.w_k.weight.detach().cpu().numpy())
                _write_f32_arr(f, tm.w_v.weight.detach().cpu().numpy())
                _write_f32_arr(f, tm.w_o.weight.detach().cpu().numpy())
                _write_modality_gate(f, tm.modality_gate)
            else:
                _write_u8(f, 1)
                _write_u32(f, tm.dim)
                _write_u8(f, 1 if tm.use_leaf_token_routing else 0)
                _write_u8(f, 0)
                _write_u8(f, 1 if cfg.use_sparse_branch_rescue else 0)
                _write_u8(f, 1 if cfg.use_sparse_leaf_rescue else 0)
                _write_u32(f, eff_prefix)
                _write_f32(f, float(tm.log_temp.detach().cpu().item()))
                _write_f32(f, float(tm.path_weight.detach().cpu().item()))
                _write_f32(f, float(tm.qb_proto_route_w.detach().cpu().item()))
                _write_f32(
                    f,
                    float(tm.log_temp_route.detach().cpu().item()) if tm.log_temp_route is not None else 1.252763,
                )
                _write_f32(
                    f,
                    float(tm.log_temp_joint.detach().cpu().item()) if tm.log_temp_joint is not None else 1.252763,
                )

                re = tm.root_expert
                _write_u32(f, re.fc1.weight.shape[0])
                _write_f32(f, re.max_norm)
                _write_f32_arr(f, re.fc1.weight.detach().cpu().numpy())
                _write_f32_arr(f, re.fc2.weight.detach().cpu().numpy())

                tca = tm.token_cross_attn
                if tca is not None:
                    empty_f32 = np.zeros((0,), dtype=np.float32)
                    _write_u8(f, 1)
                    _write_u32(f, tca.attn_dim)
                    _write_u32(f, tca.n_heads)
                    _write_u32(f, tca.tok_proj_rank)
                    _write_u32(f, tca.sal_hidden)
                    _write_f32(f, tca.max_norm)
                    _write_u8(f, 1 if tca.use_dynamic_proto else 0)
                    _write_f32_arr(f, tca.tok_norm.weight.detach().cpu().numpy())
                    _write_f32_arr(f, tca.tok_norm.bias.detach().cpu().numpy())
                    _write_f32_arr(f, tca.proto_norm.weight.detach().cpu().numpy())
                    _write_f32_arr(f, tca.proto_norm.bias.detach().cpu().numpy())
                    _write_f32_arr(f, tca.w_q.weight.detach().cpu().numpy())
                    _write_f32_arr(f, tca.w_k.weight.detach().cpu().numpy())
                    _write_f32_arr(f, tca.w_v.weight.detach().cpu().numpy())
                    _write_f32_arr(f, tca.w_o.weight.detach().cpu().numpy())
                    if tca.salience_net is not None:
                        _write_f32_arr(f, tca.salience_net[0].weight.detach().cpu().numpy())
                        _write_f32_arr(f, tca.salience_net[0].bias.detach().cpu().numpy())
                        _write_f32_arr(f, tca.salience_net[3].weight.detach().cpu().numpy())
                        _write_f32_arr(f, tca.salience_net[3].bias.detach().cpu().numpy())
                    else:
                        _write_f32_arr(f, empty_f32)
                        _write_f32_arr(f, empty_f32)
                        _write_f32_arr(f, empty_f32)
                        _write_f32_arr(f, empty_f32)
                    if tca.tok_proj_down is not None and tca.tok_proj_up is not None:
                        _write_f32_arr(f, tca.tok_proj_down.weight.detach().cpu().numpy())
                        _write_f32_arr(f, tca.tok_proj_up.weight.detach().cpu().numpy())
                    else:
                        _write_f32_arr(f, empty_f32)
                        _write_f32_arr(f, empty_f32)
                    _write_f32(f, float(tca.geo_beta.detach().cpu().item()))
                    _write_f32(f, float(tca.geo_val_gate.detach().cpu().item()))
                    _write_f32(f, float(tca.proj_val_gate.detach().cpu().item()))
                    _write_f32(f, float(tca.tok_route_scale.detach().cpu().item()))
                    _write_f32(f, float(tca.tok_maxsim_weight.detach().cpu().item()))
                    _write_f32(f, float(tca.leaf_tok_route_w.detach().cpu().item()))
                    _write_f32(f, float(tca.out_max_norm))
                else:
                    _write_u8(f, 0)

                _write_modality_gate(f, tm.modality_gate)
        else:
            _write_u8(f, 0)


def export_bundle_from_engine(
    engine,
    out_dir: str,
    doc_ids: list[str] | None = None,
    export_encoder: bool = True,
    default_beams: tuple[int, ...] | list[int] | None = None,
    sparse_encoder_meta: dict | None = None,
) -> dict:
    if engine.index.doc_keys_np is None:
        raise RuntimeError("export_bundle_from_engine requires a built index")
    os.makedirs(out_dir, exist_ok=True)
    n_docs = int(engine.index.n_docs)
    if doc_ids is None:
        resolved_doc_ids = [str(i) for i in range(n_docs)]
    else:
        if len(doc_ids) != n_docs:
            raise ValueError(f"doc_ids length {len(doc_ids)} != index n_docs {n_docs}")
        resolved_doc_ids = [str(x) for x in doc_ids]

    index_file = "index.htmm"
    doc_ids_file = "doc_ids.json"
    export_engine_to_htmm(engine, os.path.join(out_dir, index_file))

    with open(os.path.join(out_dir, doc_ids_file), "w", encoding="utf-8") as f:
        json.dump(resolved_doc_ids, f, ensure_ascii=False)

    dense_encoder_meta = None
    if export_encoder and engine.lora_encoder is not None:
        enc_subdir = "query_encoder"
        enc_meta = engine.lora_encoder.export_merged_safetensors(os.path.join(out_dir, enc_subdir))
        enc_meta["dir"] = enc_subdir
        enc_meta["max_query_len"] = int(engine.cfg.max_query_len)
        dense_encoder_meta = enc_meta

    if default_beams is not None:
        beams_list = [int(b) for b in default_beams]
    elif int(engine.index.depth) == 2:
        beams_list = [8, 28]
    else:
        beams_list = [6] * (int(engine.index.depth) - 1) + [28]

    head_type = (
        "polytree"
        if isinstance(engine.text_model, MultiViewTreeHead)
        else ("cross_attn" if engine.text_model is not None else None)
    )
    manifest = {
        "format": BUNDLE_FORMAT,
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "ht_mem_version": HT_MEM_VERSION,
        "mode": str(engine.mode),
        "head_type": head_type,
        "index_file": index_file,
        "doc_ids_file": doc_ids_file,
        "n_docs": n_docs,
        "dim": int(engine.index.dim),
        "depth": int(engine.index.depth),
        "has_sparse": bool(engine.index.has_sparse),
        "has_text_model": bool(engine.text_model is not None),
        "default_beams": beams_list,
        "dense_encoder": dense_encoder_meta,
        "sparse_encoder": sparse_encoder_meta,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest
