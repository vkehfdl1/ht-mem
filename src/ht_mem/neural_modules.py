import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .math_ops import zscore_t


class ResidualMLPExpert(nn.Module):
    def __init__(self, dim: int, hidden: int, max_norm: float = 0.50, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.max_norm = max_norm
        nn.init.normal_(self.fc1.weight, std=0.04)
        nn.init.zeros_(self.fc2.weight)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        raw = self.fc2(self.drop(F.silu(self.fc1(q))))
        norms = raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = torch.clamp(self.max_norm / norms, max=1.0)
        return F.normalize(q + raw * scale, p=2, dim=-1)


def build_content_mask(raw_mask: torch.Tensor, prefix_tokens: int = 8) -> torch.Tensor:
    bsz, seq_len = raw_mask.shape
    pos = torch.arange(seq_len, device=raw_mask.device).unsqueeze(0)
    lengths = raw_mask.sum(dim=1, keepdim=True)
    mask = raw_mask.bool() & (pos >= (1 + prefix_tokens)) & (pos < (lengths - 1))
    mask[:, 0] = True
    return mask


class ConfidenceAdaptiveModalityGate(nn.Module):
    def __init__(
        self,
        dim: int,
        gate_hidden: int = 24,
        use_adaptive: bool = True,
        dropout: float = 0.15,
        init_route_logit: float = -0.65,
        init_score_logit: float = -0.25,
    ):
        super().__init__()
        self.dim = int(dim)
        self.gate_hidden = int(gate_hidden)
        self.use_adaptive = bool(use_adaptive)
        self.base_logits = nn.Parameter(torch.tensor([init_route_logit, init_score_logit], dtype=torch.float32))
        if self.use_adaptive:
            self.fc_dn = nn.Linear(self.dim, self.gate_hidden, bias=True)
            self.fc_stats = nn.Linear(7, 16, bias=True)
            self.ln = nn.LayerNorm(self.gate_hidden + 16)
            self.drop_in = nn.Dropout(dropout * 0.5) if dropout > 0.0 else nn.Identity()
            self.drop_h = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
            self.fc_out = nn.Linear(self.gate_hidden + 16, 2, bias=False)
            nn.init.normal_(self.fc_dn.weight, std=0.04)
            nn.init.zeros_(self.fc_dn.bias)
            nn.init.normal_(self.fc_stats.weight, std=0.12)
            nn.init.zeros_(self.fc_stats.bias)
            nn.init.zeros_(self.fc_out.weight)
        else:
            self.fc_dn = None
            self.fc_stats = None
            self.ln = None
            self.drop_in = None
            self.drop_h = None
            self.fc_out = None

    def forward(
        self,
        q_dn: torch.Tensor,
        sparse_stats: torch.Tensor,
        dense_branch_margin: torch.Tensor,
        sparse_branch_margin: torch.Tensor,
        freeze_delta: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = q_dn.shape[0]
        base = (2.5 * torch.tanh(self.base_logits / 2.5)).unsqueeze(0).expand(bsz, 2)
        if not self.use_adaptive or self.fc_out is None or freeze_delta:
            delta = torch.zeros((bsz, 2), dtype=q_dn.dtype, device=q_dn.device)
            logits = base
        else:
            dn_m = dense_branch_margin.clamp(0.0, 5.0).unsqueeze(-1) / 5.0
            sp_m = sparse_branch_margin.clamp(0.0, 5.0).unsqueeze(-1) / 5.0
            stats7 = torch.cat([sparse_stats, dn_m, sp_m], dim=-1)
            h_dn = self.fc_dn(self.drop_in(q_dn))
            h_st = self.fc_stats(stats7)
            h = F.silu(self.ln(torch.cat([h_dn, h_st], dim=-1)))
            delta = 1.6 * torch.tanh(self.fc_out(self.drop_h(h)) / 1.6)
            logits = base + delta
        alpha_route = torch.sigmoid(logits[:, 0])
        alpha_score = torch.sigmoid(logits[:, 1])
        return alpha_route, alpha_score, delta


class PrototypeTokenCrossAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        attn_dim: int = 96,
        n_heads: int = 4,
        tok_proj_rank: int = 48,
        sal_hidden: int = 48,
        max_norm: float = 0.55,
        dropout: float = 0.08,
        use_dynamic_proto: bool = True,
        zero_gate_init: bool = False,
        out_max_norm: float = 0.85,
    ):
        super().__init__()
        self.dim = dim
        self.attn_dim = attn_dim
        self.n_heads = n_heads
        self.head_dim = attn_dim // n_heads
        self.tok_proj_rank = int(tok_proj_rank)
        self.sal_hidden = int(sal_hidden)
        self.max_norm = float(max_norm)
        self.out_max_norm = float(out_max_norm)
        self.use_dynamic_proto = use_dynamic_proto

        self.tok_norm = nn.LayerNorm(dim)
        self.proto_norm = nn.LayerNorm(dim)
        self.w_q = nn.Linear(dim, attn_dim, bias=False)
        self.w_k = nn.Linear(dim, attn_dim, bias=False)
        self.w_v = nn.Linear(dim, attn_dim, bias=False)
        self.w_o = nn.Linear(attn_dim, dim, bias=False)
        if zero_gate_init:
            nn.init.normal_(self.w_o.weight, std=0.02)
        else:
            nn.init.zeros_(self.w_o.weight)
        self.attn_drop = nn.Dropout(dropout)

        if self.sal_hidden > 0:
            self.salience_net = nn.Sequential(
                nn.Linear(dim, self.sal_hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(self.sal_hidden, 1),
            )
            nn.init.zeros_(self.salience_net[3].weight)
            nn.init.zeros_(self.salience_net[3].bias)
        else:
            self.salience_net = None

        if self.tok_proj_rank > 0:
            self.tok_proj_down = nn.Linear(dim, self.tok_proj_rank, bias=False)
            self.tok_proj_up = nn.Linear(self.tok_proj_rank, dim, bias=False)
            nn.init.normal_(self.tok_proj_down.weight, std=0.04)
            nn.init.zeros_(self.tok_proj_up.weight)
        else:
            self.tok_proj_down = None
            self.tok_proj_up = None

        self.geo_beta = nn.Parameter(torch.tensor(8.0, dtype=torch.float32))
        init_geo_val = 0.0 if zero_gate_init else 0.20
        init_proj_val = 0.0 if zero_gate_init else 0.50
        init_route_s = 0.0 if zero_gate_init else 0.15
        init_maxsim_w = 0.0 if zero_gate_init else 0.18
        init_leaf_rw = 0.0 if zero_gate_init else 0.22
        self.geo_val_gate = nn.Parameter(torch.tensor(init_geo_val, dtype=torch.float32))
        self.proj_val_gate = nn.Parameter(torch.tensor(init_proj_val, dtype=torch.float32))
        self.tok_route_scale = nn.Parameter(torch.tensor(init_route_s, dtype=torch.float32))
        self.tok_maxsim_weight = nn.Parameter(torch.tensor(init_maxsim_w, dtype=torch.float32))
        self.leaf_tok_route_w = nn.Parameter(torch.tensor(init_leaf_rw, dtype=torch.float32))

    def encode_tokens(
        self,
        h_tok: torch.Tensor,
        content_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h_tok.shape
        h_norm = self.tok_norm(h_tok)
        if self.tok_proj_down is not None and self.tok_proj_up is not None:
            h_space = F.normalize(h_tok + 0.30 * self.tok_proj_up(F.silu(self.tok_proj_down(h_norm))), p=2, dim=-1)
        else:
            h_space = F.normalize(h_tok, p=2, dim=-1)
        k = self.w_k(h_norm).view(bsz, seq_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.w_v(h_norm).view(bsz, seq_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        if self.salience_net is not None:
            sal_bias = self.salience_net(h_norm).squeeze(-1)
        else:
            sal_bias = torch.zeros((bsz, seq_len), dtype=h_tok.dtype, device=h_tok.device)

        content_only = content_mask.clone()
        if seq_len > 1:
            has_non_cls = content_only[:, 1:].any(dim=1)
            content_only[has_non_cls, 0] = False
        return h_space, k, v, sal_bias, content_mask, content_only

    def attend_node_vectors(
        self,
        node_vecs: torch.Tensor,
        geo_aff: torch.Tensor,
        h_space: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sal_bias: torch.Tensor,
        content_mask: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, n_nodes, _ = node_vecs.shape
        p_norm = self.proto_norm(node_vecs)
        q = self.w_q(p_norm).view(bsz, n_nodes, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + torch.clamp(self.geo_beta, 1.0, 24.0) * geo_aff.unsqueeze(1)
        scores = scores + sal_bias.unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(~content_mask.unsqueeze(1).unsqueeze(2), -1e4)
        attn_weights = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn_weights)

        geo_ctx = F.normalize(torch.matmul(attn.mean(dim=1), h_space), p=2, dim=-1)
        ctx = torch.matmul(attn, v).permute(0, 2, 1, 3).contiguous().view(bsz, n_nodes, self.attn_dim)
        delta = self.w_o(ctx)
        d_scale = torch.clamp(self.max_norm / delta.norm(dim=-1, keepdim=True).clamp(min=1e-8), max=1.0)
        raw_out = (
            torch.clamp(self.geo_val_gate, 0.0, 0.85) * geo_ctx
            + torch.clamp(self.proj_val_gate, 0.0, 1.5) * (delta * d_scale)
        )
        out_scale = torch.clamp(self.out_max_norm / raw_out.norm(dim=-1, keepdim=True).clamp(min=1e-8), max=1.0)
        out = raw_out * out_scale
        if return_attn:
            return out, attn_weights
        return out

    def forward_branches(
        self,
        q0: torch.Tensor,
        h_space: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sal_bias: torch.Tensor,
        content_mask: torch.Tensor,
        content_only: torch.Tensor,
        branch_summary: torch.Tensor,
        root_protos: torch.Tensor,
        root_proto_mask: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = h_space.shape
        n_branches, n_protos, _ = root_protos.shape
        protos_flat = root_protos.reshape(n_branches * n_protos, dim)
        tok_proto_sims = torch.matmul(h_space.reshape(bsz * seq_len, dim), protos_flat.T)
        tok_proto_sims = tok_proto_sims.view(bsz, seq_len, n_branches, n_protos)
        tok_proto_sims = tok_proto_sims.masked_fill(~root_proto_mask.unsqueeze(0).unsqueeze(0), -1e4)
        tok_branch_max = tok_proto_sims.max(dim=-1).values
        geo_aff = tok_branch_max.permute(0, 2, 1)

        if self.use_dynamic_proto:
            q0_psims = torch.matmul(q0, protos_flat.T).view(bsz, n_branches, n_protos)
            q0_psims = q0_psims.masked_fill(~root_proto_mask.unsqueeze(0), -1e4)
            p_wts = F.softmax(10.0 * q0_psims, dim=-1)
            dyn_proto = torch.einsum("bnm,nmd->bnd", p_wts, root_protos)
            node_vecs = F.normalize(0.5 * branch_summary.unsqueeze(0) + 0.5 * dyn_proto, p=2, dim=-1)
        else:
            node_vecs = branch_summary.unsqueeze(0).expand(bsz, -1, -1)

        if return_attn:
            branch_delta, attn_weights = self.attend_node_vectors(
                node_vecs, geo_aff, h_space, k, v, sal_bias, content_mask, return_attn=True
            )
        else:
            branch_delta = self.attend_node_vectors(node_vecs, geo_aff, h_space, k, v, sal_bias, content_mask)
            attn_weights = None
        sal_w = F.softmax(sal_bias.masked_fill(~content_only, -1e4), dim=-1)
        sal_weighted_sim = torch.bmm(sal_w.unsqueeze(1), tok_branch_max).squeeze(1)
        lse_sim = torch.logsumexp(10.0 * tok_branch_max.masked_fill(~content_only.unsqueeze(-1), -1e4), dim=1) / 10.0
        tok_route_bonus = (
            torch.clamp(self.tok_maxsim_weight, 0.0, 1.0) * lse_sim
            + torch.clamp(self.tok_route_scale, 0.0, 1.0) * sal_weighted_sim
        )
        if return_attn:
            return branch_delta, tok_route_bonus, attn_weights
        return branch_delta, tok_route_bonus

    def leaf_token_route_bonus(
        self,
        h_space_single: torch.Tensor,
        sal_bias_single: torch.Tensor,
        content_only_single: torch.Tensor,
        leaf_cents: torch.Tensor,
        leaf_valid: torch.Tensor,
    ) -> torch.Tensor:
        sims = torch.matmul(h_space_single, leaf_cents.T)
        sal_w = F.softmax(sal_bias_single.masked_fill(~content_only_single, -1e4), dim=-1)
        sal_sim = torch.matmul(sal_w, sims)
        lse_sim = torch.logsumexp(10.0 * sims.masked_fill(~content_only_single.unsqueeze(-1), -1e4), dim=0) / 10.0
        bonus = torch.clamp(self.leaf_tok_route_w, 0.0, 0.8) * (0.5 * lse_sim + 0.5 * sal_sim)
        return bonus.masked_fill(~leaf_valid, -1e4)

    def leaf_token_route_bonus_batched(
        self,
        h_space_single: torch.Tensor,
        sal_bias_single: torch.Tensor,
        content_only_single: torch.Tensor,
        leaf_cents_sel: torch.Tensor,
        leaf_valid_sel: torch.Tensor,
    ) -> torch.Tensor:
        k_b, max_l, dim = leaf_cents_sel.shape
        seq_len = h_space_single.shape[0]
        sims = torch.matmul(h_space_single, leaf_cents_sel.reshape(k_b * max_l, dim).T).view(seq_len, k_b, max_l)
        sal_w = F.softmax(sal_bias_single.masked_fill(~content_only_single, -1e4), dim=-1)
        sal_sim = torch.einsum("l,lkm->km", sal_w, sims)
        lse_sim = torch.logsumexp(10.0 * sims.masked_fill(~content_only_single.view(seq_len, 1, 1), -1e4), dim=0) / 10.0
        bonus = torch.clamp(self.leaf_tok_route_w, 0.0, 0.8) * (0.5 * lse_sim + 0.5 * sal_sim)
        return bonus.masked_fill(~leaf_valid_sel, -1e4)

class ContentAddressedTextTreeModule(nn.Module):
    def __init__(
        self,
        dim: int,
        root_protos: np.ndarray,
        root_proto_mask: np.ndarray,
        branch_summary: np.ndarray,
        leaf_centroids: np.ndarray,
        leaf_valid_mask: np.ndarray,
        root_hidden: int = 96,
        attn_dim: int = 96,
        attn_heads: int = 4,
        tok_proj_rank: int = 48,
        sal_hidden: int = 48,
        attn_max_norm: float = 0.55,
        attn_out_max_norm: float = 0.85,
        use_token_attn: bool = True,
        use_leaf_token_routing: bool = True,
        use_dynamic_proto: bool = True,
        zero_gate_init: bool = False,
        dropout: float = 0.08,
        attn_dropout: float | None = None,
        use_modality_gate: bool = False,
        use_adaptive_gate: bool = True,
        gate_hidden: int = 24,
        gate_dropout: float = 0.15,
    ):
        super().__init__()
        self.dim = dim
        self.n_branches = root_protos.shape[0]
        self.max_leaves_per_branch = leaf_centroids.shape[1]
        self.use_token_attn = use_token_attn
        self.use_leaf_token_routing = use_leaf_token_routing
        self.use_modality_gate = bool(use_modality_gate)

        self.register_buffer("root_protos", torch.tensor(root_protos, dtype=torch.float32))
        self.register_buffer("root_proto_mask", torch.tensor(root_proto_mask, dtype=torch.bool))
        self.register_buffer("branch_summary", torch.tensor(branch_summary, dtype=torch.float32))
        self.register_buffer("leaf_centroids", torch.tensor(leaf_centroids, dtype=torch.float32))
        self.register_buffer("leaf_valid_mask", torch.tensor(leaf_valid_mask, dtype=torch.bool))

        self.root_expert = ResidualMLPExpert(dim, root_hidden, max_norm=0.50, dropout=dropout)
        eff_attn_drop = dropout if attn_dropout is None else float(attn_dropout)
        self.token_cross_attn = (
            PrototypeTokenCrossAttention(
                dim,
                attn_dim=attn_dim,
                n_heads=attn_heads,
                tok_proj_rank=tok_proj_rank,
                sal_hidden=sal_hidden,
                max_norm=attn_max_norm,
                dropout=eff_attn_drop,
                use_dynamic_proto=use_dynamic_proto,
                zero_gate_init=zero_gate_init,
                out_max_norm=attn_out_max_norm,
            )
            if use_token_attn
            else None
        )

        self.log_temp = nn.Parameter(torch.tensor(math.log(18.0), dtype=torch.float32))
        self.path_weight = nn.Parameter(torch.tensor(0.18, dtype=torch.float32))
        self.qb_proto_route_w = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

        if self.use_modality_gate:
            self.modality_gate = ConfidenceAdaptiveModalityGate(
                dim=dim,
                gate_hidden=gate_hidden,
                use_adaptive=use_adaptive_gate,
                dropout=gate_dropout,
            )
            self.log_temp_route = nn.Parameter(torch.tensor(math.log(3.5), dtype=torch.float32))
            self.log_temp_joint = nn.Parameter(torch.tensor(math.log(3.5), dtype=torch.float32))
        else:
            self.modality_gate = None
            self.log_temp_route = None
            self.log_temp_joint = None

    def sync_index_buffers(
        self,
        root_protos: np.ndarray,
        root_proto_mask: np.ndarray,
        branch_summary: np.ndarray,
        leaf_centroids: np.ndarray,
        leaf_valid_mask: np.ndarray,
    ):
        dev = self.root_protos.device
        self.n_branches = int(root_protos.shape[0])
        self.max_leaves_per_branch = int(leaf_centroids.shape[1])
        self.root_protos = torch.tensor(root_protos, dtype=torch.float32, device=dev)
        self.root_proto_mask = torch.tensor(root_proto_mask, dtype=torch.bool, device=dev)
        self.branch_summary = torch.tensor(branch_summary, dtype=torch.float32, device=dev)
        self.leaf_centroids = torch.tensor(leaf_centroids, dtype=torch.float32, device=dev)
        self.leaf_valid_mask = torch.tensor(leaf_valid_mask, dtype=torch.bool, device=dev)

    def compute_modality_alphas(
        self,
        q_dn: torch.Tensor,
        sparse_stats: torch.Tensor,
        dn_branch_logits: torch.Tensor,
        sp_branch_logits: torch.Tensor,
        freeze_delta: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.modality_gate is None:
            bsz = q_dn.shape[0]
            z = torch.zeros(bsz, dtype=q_dn.dtype, device=q_dn.device)
            return z, z, torch.zeros((bsz, 2), dtype=q_dn.dtype, device=q_dn.device)
        dn_z = zscore_t(dn_branch_logits.detach(), dim=-1)
        sp_z = zscore_t(sp_branch_logits.detach(), dim=-1)
        if dn_z.shape[1] >= 2:
            dn_t2 = torch.topk(dn_z, k=2, dim=-1).values
            sp_t2 = torch.topk(sp_z, k=2, dim=-1).values
            dn_margin = dn_t2[:, 0] - dn_t2[:, 1]
            sp_margin = sp_t2[:, 0] - sp_t2[:, 1]
        else:
            dn_margin = torch.zeros(q_dn.shape[0], dtype=q_dn.dtype, device=q_dn.device)
            sp_margin = torch.zeros(q_dn.shape[0], dtype=q_dn.dtype, device=q_dn.device)
        return self.modality_gate(
            q_dn.detach(),
            sparse_stats,
            dn_margin,
            sp_margin,
            freeze_delta=freeze_delta,
        )

    def compute_branch_queries_and_root_logits(
        self,
        cls_norm: torch.Tensor,
        h_tok: torch.Tensor | None = None,
        content_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple | None]:
        q0 = self.root_expert(cls_norm)
        bsz = q0.shape[0]
        n_b, n_m, dim = self.root_protos.shape

        protos_flat = self.root_protos.reshape(n_b * n_m, dim)
        p_sims = torch.matmul(q0, protos_flat.T).view(bsz, n_b, n_m)
        p_sims = p_sims.masked_fill(~self.root_proto_mask.unsqueeze(0), -1e4)
        root_hop = torch.logsumexp(16.0 * p_sims, dim=-1) / 16.0

        tok_cache = None
        if self.token_cross_attn is not None and h_tok is not None and content_mask is not None:
            tok_cache = self.token_cross_attn.encode_tokens(h_tok, content_mask)
            h_space, k_t, v_t, sal_bias, cmask, conly = tok_cache
            tok_delta, tok_bonus = self.token_cross_attn.forward_branches(
                q0, h_space, k_t, v_t, sal_bias, cmask, conly, self.branch_summary, self.root_protos, self.root_proto_mask
            )
            qb_all = F.normalize(q0.unsqueeze(1) + tok_delta, p=2, dim=-1)
            qb_psims = torch.einsum("bnd,nmd->bnm", qb_all, self.root_protos)
            qb_psims = qb_psims.masked_fill(~self.root_proto_mask.unsqueeze(0), -1e4)
            qb_hop = torch.logsumexp(16.0 * qb_psims, dim=-1) / 16.0
            w_qb = torch.clamp(self.qb_proto_route_w, 0.0, 1.0)
            root_logits = (1.0 - w_qb) * root_hop + w_qb * qb_hop + tok_bonus
        else:
            qb_all = q0.unsqueeze(1).expand(bsz, n_b, dim)
            root_logits = root_hop

        return q0, qb_all, root_logits, tok_cache

    def leaf_logits_for_branch(
        self,
        b_id: int,
        qb: torch.Tensor,
        tok_cache_item: tuple | None = None,
    ) -> torch.Tensor:
        cents = self.leaf_centroids[b_id]
        valid = self.leaf_valid_mask[b_id]
        base = qb @ cents.T
        if self.use_leaf_token_routing and self.token_cross_attn is not None and tok_cache_item is not None:
            h_sp, _, _, sal_b, _, conly = tok_cache_item
            l_bonus = self.token_cross_attn.leaf_token_route_bonus(h_sp, sal_b, conly, cents, valid)
            base = base + l_bonus.unsqueeze(0)
        return base.masked_fill(~valid.unsqueeze(0), -1e4)

    def leaf_logits_selected(
        self,
        top_b_idx: torch.Tensor,
        qb_sel: torch.Tensor,
        tok_cache_item: tuple | None = None,
    ) -> torch.Tensor:
        cents = self.leaf_centroids[top_b_idx]
        valid = self.leaf_valid_mask[top_b_idx]
        base = torch.einsum("kd,kld->kl", qb_sel, cents)
        if self.use_leaf_token_routing and self.token_cross_attn is not None and tok_cache_item is not None:
            h_sp, _, _, sal_b, _, conly = tok_cache_item
            l_bonus = self.token_cross_attn.leaf_token_route_bonus_batched(h_sp, sal_b, conly, cents, valid)
            base = base + l_bonus
        return base.masked_fill(~valid, -1e4)


class MultiViewTreeHead(nn.Module):
    def __init__(
        self,
        dim: int,
        root_protos: np.ndarray,
        root_proto_mask: np.ndarray,
        branch_summary: np.ndarray,
        leaf_centroids: np.ndarray,
        leaf_valid_mask: np.ndarray,
        n_views: int = 32,
        attn_dim: int = 128,
        n_heads: int = 4,
        dropout: float = 0.08,
        out_max_norm: float = 0.85,
        delta_max_norm: float = 0.65,
        use_route_cls_blend: bool = False,
        use_modality_gate: bool = False,
        use_adaptive_gate: bool = True,
        gate_hidden: int = 24,
        gate_dropout: float = 0.15,
    ):
        super().__init__()
        if attn_dim % n_heads != 0:
            raise ValueError(f"attn_dim ({attn_dim}) must be divisible by n_heads ({n_heads})")
        self.dim = int(dim)
        self.n_views = int(n_views)
        self.m_codes = self.n_views
        self.attn_dim = int(attn_dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.attn_dim // self.n_heads
        self.out_max_norm = float(out_max_norm)
        self.delta_max_norm = float(delta_max_norm)
        self.use_route_cls_blend = bool(use_route_cls_blend)
        self.use_modality_gate = bool(use_modality_gate)
        self.n_branches = int(root_protos.shape[0])
        self.max_leaves_per_branch = int(leaf_centroids.shape[1])

        self.register_buffer("root_protos", torch.tensor(root_protos, dtype=torch.float32))
        self.register_buffer("root_proto_mask", torch.tensor(root_proto_mask, dtype=torch.bool))
        self.register_buffer("branch_summary", torch.tensor(branch_summary, dtype=torch.float32))
        self.register_buffer("leaf_centroids", torch.tensor(leaf_centroids, dtype=torch.float32))
        self.register_buffer("leaf_valid_mask", torch.tensor(leaf_valid_mask, dtype=torch.bool))

        self.codes = nn.Parameter(torch.randn(self.n_views, self.dim, dtype=torch.float32) * 0.05)
        self.code_norm = nn.LayerNorm(self.dim)
        self.tok_norm = nn.LayerNorm(self.dim)
        self.w_q = nn.Linear(self.dim, self.attn_dim, bias=False)
        self.w_k = nn.Linear(self.dim, self.attn_dim, bias=False)
        self.w_v = nn.Linear(self.dim, self.attn_dim, bias=False)
        self.w_o = nn.Linear(self.attn_dim, self.dim, bias=False)
        nn.init.zeros_(self.w_o.weight)
        self.drop = nn.Dropout(dropout)

        self.code_scale = nn.Parameter(torch.tensor(0.50, dtype=torch.float32))
        self.log_poly_beta = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.log_temp = nn.Parameter(torch.tensor(math.log(18.0), dtype=torch.float32))
        self.route_cls_alpha = nn.Parameter(
            torch.tensor(0.0 if self.use_route_cls_blend else -20.0, dtype=torch.float32),
            requires_grad=self.use_route_cls_blend,
        )

        if self.use_modality_gate:
            self.modality_gate = ConfidenceAdaptiveModalityGate(
                dim=dim,
                gate_hidden=gate_hidden,
                use_adaptive=use_adaptive_gate,
                dropout=gate_dropout,
            )
            self.log_temp_route = nn.Parameter(torch.tensor(math.log(3.5), dtype=torch.float32))
            self.log_temp_joint = nn.Parameter(torch.tensor(math.log(3.5), dtype=torch.float32))
        else:
            self.modality_gate = None
            self.log_temp_route = None
            self.log_temp_joint = None

    def sync_index_buffers(
        self,
        root_protos: np.ndarray,
        root_proto_mask: np.ndarray,
        branch_summary: np.ndarray,
        leaf_centroids: np.ndarray,
        leaf_valid_mask: np.ndarray,
    ):
        dev = self.root_protos.device
        self.n_branches = int(root_protos.shape[0])
        self.max_leaves_per_branch = int(leaf_centroids.shape[1])
        self.root_protos = torch.tensor(root_protos, dtype=torch.float32, device=dev)
        self.root_proto_mask = torch.tensor(root_proto_mask, dtype=torch.bool, device=dev)
        self.branch_summary = torch.tensor(branch_summary, dtype=torch.float32, device=dev)
        self.leaf_centroids = torch.tensor(leaf_centroids, dtype=torch.float32, device=dev)
        self.leaf_valid_mask = torch.tensor(leaf_valid_mask, dtype=torch.bool, device=dev)

    def _view_inputs(
        self, h_tok: torch.Tensor, content_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h_tok.shape
        h_n = self.tok_norm(h_tok)
        c_n = self.code_norm(self.codes).unsqueeze(0).expand(bsz, -1, -1)
        q = self.w_q(c_n).view(bsz, self.n_views, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.w_k(h_n).view(bsz, seq_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.w_v(h_n).view(bsz, seq_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        return scores.masked_fill(~content_mask.unsqueeze(1).unsqueeze(2), -1e4), v

    def _view_offsets(self, attn: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        ctx = torch.matmul(attn, v).permute(0, 2, 1, 3).contiguous().view(len(v), self.n_views, self.attn_dim)
        delta = self.w_o(ctx)
        d_scale = torch.clamp(self.delta_max_norm / delta.norm(dim=-1, keepdim=True).clamp(min=1e-8), max=1.0)
        raw_out = torch.clamp(self.code_scale, 0.0, 2.0) * (delta * d_scale)
        out_scale = torch.clamp(self.out_max_norm / raw_out.norm(dim=-1, keepdim=True).clamp(min=1e-8), max=1.0)
        return raw_out * out_scale

    def specialization_loss(
        self, cls_norm: torch.Tensor, h_tok: torch.Tensor, content_mask: torch.Tensor
    ) -> torch.Tensor:
        tokens = content_mask.clone()
        tokens[:, 0] = False
        lengths = tokens.sum(1, keepdim=True)
        slots = torch.arange(self.n_views, device=h_tok.device)
        ranks = (2 * slots + 1) * lengths // (2 * self.n_views)
        positions = (tokens.cumsum(1)[:, None] > ranks[:, :, None]).long().argmax(-1)
        hidden = h_tok.detach()
        logits, values = self._view_inputs(hidden, content_mask)
        indices = positions[:, None, :, None].expand(-1, self.n_heads, -1, -1)
        routing = -logits.log_softmax(-1).gather(-1, indices).mean((1, 2, 3))
        offsets = self._view_offsets(logits.softmax(-1), values)
        anchor = F.normalize(cls_norm.detach(), dim=-1)[:, None]
        views = F.normalize(anchor + offsets, dim=-1)
        targets = hidden.gather(1, positions[:, :, None].expand(-1, -1, self.dim))
        targets = targets - targets.mean(1, keepdim=True)
        targets = targets - (targets * anchor).sum(-1, keepdim=True) * anchor
        targets = F.normalize(targets, dim=-1)
        residual = views - 0.25 * targets
        centered = residual - residual.mean(1, keepdim=True)
        separation = centered.square().sum(-1).mean(1)
        active = (lengths[:, 0] > 1).to(separation.dtype)
        return ((separation + 0.1 * routing) * active).sum() / active.sum().clamp_min(1)

    def encode_views(
        self,
        cls_norm: torch.Tensor,
        h_tok: torch.Tensor,
        content_mask: torch.Tensor,
        return_delta_norm: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        scores, v = self._view_inputs(h_tok, content_mask)
        bounded = self._view_offsets(self.drop(F.softmax(scores, dim=-1)), v)
        cls_u = F.normalize(cls_norm, p=2, dim=-1)
        y_q = F.normalize(cls_u.unsqueeze(1) + bounded, p=2, dim=-1)
        if return_delta_norm:
            return y_q, bounded.norm(dim=-1)
        return y_q

    def score_single_cands(self, y_q_single: torch.Tensor, cand_embs: torch.Tensor) -> torch.Tensor:
        beta = torch.exp(self.log_poly_beta).clamp(1.0, 32.0)
        sims = torch.mm(cand_embs, y_q_single.T)
        w = F.softmax(beta * sims, dim=-1)
        return (w * sims).sum(dim=-1)

    def score_batch_cands(self, y_q: torch.Tensor, cand_embs: torch.Tensor) -> torch.Tensor:
        beta = torch.exp(self.log_poly_beta).clamp(1.0, 32.0)
        sims = torch.einsum("bmd,nd->bmn", y_q, cand_embs)
        w = F.softmax(beta * sims, dim=1)
        return (w * sims).sum(dim=1)

    def score_candidates(self, y_q: torch.Tensor, cand_vecs: torch.Tensor) -> torch.Tensor:
        if y_q.ndim == 2:
            return self.score_single_cands(y_q, cand_vecs)
        return self.score_batch_cands(y_q, cand_vecs)

    def compute_modality_alphas(
        self,
        q_dn: torch.Tensor,
        sparse_stats: torch.Tensor,
        dn_branch_logits: torch.Tensor,
        sp_branch_logits: torch.Tensor,
        freeze_delta: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.modality_gate is None:
            bsz = q_dn.shape[0]
            z = torch.zeros(bsz, dtype=q_dn.dtype, device=q_dn.device)
            return z, z, torch.zeros((bsz, 2), dtype=q_dn.dtype, device=q_dn.device)
        dn_z = zscore_t(dn_branch_logits.detach(), dim=-1)
        sp_z = zscore_t(sp_branch_logits.detach(), dim=-1)
        if dn_z.shape[1] >= 2:
            dn_t2 = torch.topk(dn_z, k=2, dim=-1).values
            sp_t2 = torch.topk(sp_z, k=2, dim=-1).values
            dn_margin = dn_t2[:, 0] - dn_t2[:, 1]
            sp_margin = sp_t2[:, 0] - sp_t2[:, 1]
        else:
            dn_margin = torch.zeros(q_dn.shape[0], dtype=q_dn.dtype, device=q_dn.device)
            sp_margin = torch.zeros(q_dn.shape[0], dtype=q_dn.dtype, device=q_dn.device)
        return self.modality_gate(
            q_dn.detach(),
            sparse_stats,
            dn_margin,
            sp_margin,
            freeze_delta=freeze_delta,
        )

    def compute_root_logits(
        self,
        cls_norm: torch.Tensor,
        y_q: torch.Tensor,
        nb_eff: int | None = None,
    ) -> torch.Tensor:
        rp = self.root_protos if nb_eff is None else self.root_protos[:nb_eff]
        rpm = self.root_proto_mask if nb_eff is None else self.root_proto_mask[:nb_eff]
        n_b, n_m, dim = rp.shape
        rp_flat = rp.reshape(n_b * n_m, dim)
        p_sims = self.score_batch_cands(y_q, rp_flat).view(y_q.shape[0], n_b, n_m)
        p_sims = p_sims.masked_fill(~rpm.unsqueeze(0), -1e4)
        poly_hop = torch.logsumexp(16.0 * p_sims, dim=-1) / 16.0
        a_cls = torch.sigmoid(self.route_cls_alpha) * 0.5
        if float(a_cls.item()) <= 1e-6:
            return poly_hop
        cls_u = F.normalize(cls_norm, p=2, dim=-1)
        c_sims = torch.mm(cls_u, rp_flat.T).view(cls_u.shape[0], n_b, n_m)
        c_sims = c_sims.masked_fill(~rpm.unsqueeze(0), -1e4)
        cls_hop = torch.logsumexp(16.0 * c_sims, dim=-1) / 16.0
        return (1.0 - a_cls) * poly_hop + a_cls * cls_hop

    def compute_leaf_logits_branch(self, b_id: int, y_q_single: torch.Tensor, cls_single: torch.Tensor) -> torch.Tensor:
        cents = self.leaf_centroids[b_id]
        valid = self.leaf_valid_mask[b_id]
        poly_sc = self.score_single_cands(y_q_single, cents)
        a_cls = torch.sigmoid(self.route_cls_alpha) * 0.5
        if float(a_cls.item()) > 1e-6:
            cls_u = F.normalize(cls_single, p=2, dim=-1)
            cls_sc = torch.mv(cents, cls_u)
            sc = (1.0 - a_cls) * poly_sc + a_cls * cls_sc
        else:
            sc = poly_sc
        return sc.masked_fill(~valid, -1e4)

    def compute_leaf_logits_selected(
        self,
        top_b_idx: torch.Tensor,
        y_q_single: torch.Tensor,
        cls_single: torch.Tensor,
    ) -> torch.Tensor:
        cents = self.leaf_centroids[top_b_idx]
        valid = self.leaf_valid_mask[top_b_idx]
        k_b, max_l, dim = cents.shape
        flat_c = cents.reshape(k_b * max_l, dim)
        poly_sc = self.score_single_cands(y_q_single, flat_c).view(k_b, max_l)
        a_cls = torch.sigmoid(self.route_cls_alpha) * 0.5
        if float(a_cls.item()) > 1e-6:
            cls_u = F.normalize(cls_single, p=2, dim=-1)
            cls_sc = torch.mv(flat_c, cls_u).view(k_b, max_l)
            sc = (1.0 - a_cls) * poly_sc + a_cls * cls_sc
        else:
            sc = poly_sc
        return sc.masked_fill(~valid, -1e4)
