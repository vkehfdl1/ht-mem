import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualMLPExpert(nn.Module):
    def __init__(self, dim: int, hidden: int, max_norm: float = 0.45, init_fc2_std: float = 0.0, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.max_norm = max_norm
        nn.init.normal_(self.fc1.weight, std=0.04)
        if init_fc2_std > 0.0:
            nn.init.normal_(self.fc2.weight, std=init_fc2_std)
        else:
            nn.init.zeros_(self.fc2.weight)

    def delta(self, q: torch.Tensor) -> torch.Tensor:
        raw = self.fc2(self.drop(F.silu(self.fc1(q))))
        norms = raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = torch.clamp(self.max_norm / norms, max=1.0)
        return raw * scale

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        return F.normalize(q + self.delta(q), p=2, dim=-1)


class MultiFacetRootExpert(nn.Module):
    def __init__(self, dim: int, n_facets: int = 3, primary_hidden: int = 96, aux_hidden: int = 48):
        super().__init__()
        self.dim = dim
        self.n_facets = n_facets
        heads = [ResidualMLPExpert(dim, primary_hidden, max_norm=0.50, init_fc2_std=0.0)]
        for _ in range(max(0, n_facets - 1)):
            heads.append(ResidualMLPExpert(dim, aux_hidden, max_norm=0.55, init_fc2_std=2e-3))
        self.heads = nn.ModuleList(heads)

    def forward(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        deltas = [h.delta(q) for h in self.heads]
        facets = [F.normalize(q + d, p=2, dim=-1) for d in deltas]
        return torch.stack(facets, dim=1), torch.stack(deltas, dim=1)


class PackedBranchExpertBank(nn.Module):
    def __init__(self, n_branches: int, dim: int, hidden: int, max_norm: float = 0.38):
        super().__init__()
        self.n_branches = n_branches
        self.dim = dim
        self.hidden = hidden
        self.max_norm = max_norm
        self.w1 = nn.Parameter(torch.empty(n_branches, hidden, dim))
        self.w2 = nn.Parameter(torch.zeros(n_branches, dim, hidden))
        nn.init.normal_(self.w1, std=0.04)

    def forward_single_branch(self, q: torch.Tensor, branch_id: int) -> torch.Tensor:
        h = F.silu(F.linear(q, self.w1[branch_id]))
        delta = F.linear(h, self.w2[branch_id])
        norms = delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = torch.clamp(self.max_norm / norms, max=1.0)
        return F.normalize(q + delta * scale, p=2, dim=-1)

    def forward_indexed(self, q: torch.Tensor, branch_ids: torch.Tensor) -> torch.Tensor:
        bsz, k_b = branch_ids.shape
        flat_b = branch_ids.reshape(-1)
        w1_sel = self.w1.index_select(0, flat_b)
        w2_sel = self.w2.index_select(0, flat_b)
        q_exp = q.unsqueeze(1).expand(bsz, k_b, self.dim).reshape(bsz * k_b, self.dim, 1)
        h = F.silu(torch.bmm(w1_sel, q_exp))
        delta = torch.bmm(w2_sel, h).squeeze(-1).view(bsz, k_b, self.dim)
        norms = delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = torch.clamp(self.max_norm / norms, max=1.0)
        return F.normalize(q.unsqueeze(1) + delta * scale, p=2, dim=-1)


class Hop2BridgeMLP(nn.Module):
    def __init__(self, dim: int, hidden: int = 128, max_norm: float = 0.85):
        super().__init__()
        self.fc1 = nn.Linear(dim * 3, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=False)
        self.gate_proj = nn.Linear(dim * 3, 1, bias=True)
        self.max_norm = max_norm
        nn.init.normal_(self.fc1.weight, std=0.03)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -0.5)

    def forward(self, q0: torch.Tensor, d_anchor: torch.Tensor, repel_anchor: bool = True) -> torch.Tensor:
        proj = (q0 * d_anchor).sum(dim=-1, keepdim=True) * d_anchor
        orth = F.normalize(q0 - 0.65 * proj, p=2, dim=-1) if repel_anchor else q0
        feat = torch.cat([q0, d_anchor, q0 - d_anchor], dim=-1)
        raw = self.fc2(F.silu(self.fc1(feat)))
        norms = raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        delta = raw * torch.clamp(self.max_norm / norms, max=1.0)
        gate = torch.sigmoid(self.gate_proj(feat))
        return F.normalize(orth + gate * delta, p=2, dim=-1)


class VectorE2ETreeModule(nn.Module):
    def __init__(
        self,
        dim: int,
        n_branches: int,
        max_leaves_per_branch: int,
        root_protos: np.ndarray,
        root_proto_mask: np.ndarray,
        leaf_centroids: np.ndarray,
        leaf_valid_mask: np.ndarray,
        n_facets: int = 3,
        root_hidden: int = 96,
        aux_hidden: int = 48,
        branch_hidden: int = 32,
        content_addressed: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.n_branches = n_branches
        self.max_leaves_per_branch = max_leaves_per_branch
        self.n_facets = n_facets
        self.content_addressed = content_addressed

        self.root_expert = MultiFacetRootExpert(dim, n_facets=n_facets, primary_hidden=root_hidden, aux_hidden=aux_hidden)
        self.branch_experts = None if content_addressed else PackedBranchExpertBank(n_branches, dim, branch_hidden, max_norm=0.38)

        self.register_buffer("root_protos", torch.tensor(root_protos, dtype=torch.float32))
        self.register_buffer("root_proto_mask", torch.tensor(root_proto_mask, dtype=torch.bool))
        self.register_buffer("leaf_centroids", torch.tensor(leaf_centroids, dtype=torch.float32))
        self.register_buffer("leaf_valid_mask", torch.tensor(leaf_valid_mask, dtype=torch.bool))

        if content_addressed:
            self.root_router_bias = None
            self.leaf_delta_w = None
        else:
            self.root_router_bias = nn.Linear(dim, n_branches, bias=False)
            nn.init.zeros_(self.root_router_bias.weight)
            self.leaf_delta_w = nn.Parameter(torch.zeros(n_branches, max_leaves_per_branch, dim))

        self.log_temp = nn.Parameter(torch.tensor(math.log(16.0), dtype=torch.float32))
        self.router_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.leaf_delta_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.path_weight = nn.Parameter(torch.tensor(0.18, dtype=torch.float32))
        self.relax_logit = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))

    def root_route_logits_single(self, q_vec: torch.Tensor, use_bias: bool = True) -> torch.Tensor:
        n_b, n_p, dim = self.root_protos.shape
        sims = torch.mm(q_vec, self.root_protos.reshape(n_b * n_p, dim).T).view(q_vec.shape[0], n_b, n_p)
        scaled = (sims * 16.0).masked_fill(~self.root_proto_mask.unsqueeze(0), -1e4)
        hop = torch.logsumexp(scaled, dim=-1) / 16.0
        if not use_bias or self.root_router_bias is None:
            return hop
        return hop + torch.clamp(self.router_gate, 0.0, 0.65) * self.root_router_bias(q_vec)

    def root_route_logits_facets(self, q_facets: torch.Tensor) -> torch.Tensor:
        bsz, n_f, dim = q_facets.shape
        per_f = self.root_route_logits_single(q_facets.reshape(bsz * n_f, dim), use_bias=True).view(bsz, n_f, self.n_branches)
        if n_f == 1:
            return per_f[:, 0, :]
        return torch.logsumexp(per_f * 10.0, dim=1) / 10.0

    def branch_transform(self, q_facets: torch.Tensor, branch_id: int) -> torch.Tensor:
        if self.branch_experts is None:
            return q_facets
        bsz, n_f, dim = q_facets.shape
        out = self.branch_experts.forward_single_branch(q_facets.reshape(bsz * n_f, dim), branch_id)
        return out.view(bsz, n_f, dim)

    def leaf_route_logits_facets(self, branch_id: int, qb_facets: torch.Tensor, use_delta: bool = True) -> torch.Tensor:
        bsz, n_f, dim = qb_facets.shape
        flat = qb_facets.reshape(bsz * n_f, dim)
        cents = self.leaf_centroids[branch_id]
        valid = self.leaf_valid_mask[branch_id]
        base = torch.mm(flat, cents.T)
        if use_delta and self.leaf_delta_w is not None:
            delta = torch.mm(flat, self.leaf_delta_w[branch_id].T)
            base = base + torch.clamp(self.leaf_delta_gate, 0.0, 0.65) * delta
        base = base.masked_fill(~valid.unsqueeze(0), -1e4).view(bsz, n_f, -1)
        if n_f == 1:
            return base[:, 0, :]
        return torch.logsumexp(base * 10.0, dim=1) / 10.0


def build_content_mask(raw_mask: torch.Tensor, prefix_tokens: int = 8) -> torch.Tensor:
    bsz, seq_len = raw_mask.shape
    pos = torch.arange(seq_len, device=raw_mask.device).unsqueeze(0)
    lengths = raw_mask.sum(dim=1, keepdim=True)
    mask = raw_mask.bool() & (pos >= (1 + prefix_tokens)) & (pos < (lengths - 1))
    mask[:, 0] = True
    return mask


class PrototypeTokenCrossAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        attn_dim: int = 96,
        n_heads: int = 4,
        tok_proj_rank: int = 48,
        max_norm: float = 0.55,
        dropout: float = 0.08,
        use_dynamic_proto: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.attn_dim = attn_dim
        self.n_heads = n_heads
        self.head_dim = attn_dim // n_heads
        self.max_norm = max_norm
        self.use_dynamic_proto = use_dynamic_proto

        self.tok_norm = nn.LayerNorm(dim)
        self.proto_norm = nn.LayerNorm(dim)
        self.w_q = nn.Linear(dim, attn_dim, bias=False)
        self.w_k = nn.Linear(dim, attn_dim, bias=False)
        self.w_v = nn.Linear(dim, attn_dim, bias=False)
        self.w_o = nn.Linear(attn_dim, dim, bias=False)
        nn.init.zeros_(self.w_o.weight)
        self.attn_drop = nn.Dropout(dropout)

        self.salience_net = nn.Sequential(
            nn.Linear(dim, 48),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(48, 1),
        )
        nn.init.zeros_(self.salience_net[3].weight)
        nn.init.zeros_(self.salience_net[3].bias)

        self.tok_proj_down = nn.Linear(dim, tok_proj_rank, bias=False)
        self.tok_proj_up = nn.Linear(tok_proj_rank, dim, bias=False)
        nn.init.normal_(self.tok_proj_down.weight, std=0.04)
        nn.init.zeros_(self.tok_proj_up.weight)

        self.geo_beta = nn.Parameter(torch.tensor(8.0, dtype=torch.float32))
        self.geo_val_gate = nn.Parameter(torch.tensor(0.20, dtype=torch.float32))
        self.proj_val_gate = nn.Parameter(torch.tensor(0.50, dtype=torch.float32))
        self.tok_route_scale = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        self.tok_maxsim_weight = nn.Parameter(torch.tensor(0.18, dtype=torch.float32))
        self.leaf_tok_route_w = nn.Parameter(torch.tensor(0.22, dtype=torch.float32))
        self.leaf_ctx_gate = nn.Parameter(torch.tensor(0.30, dtype=torch.float32))

    def encode_tokens(
        self,
        h_tok: torch.Tensor,
        content_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h_tok.shape
        h_norm = self.tok_norm(h_tok)
        h_space = F.normalize(h_tok + 0.30 * self.tok_proj_up(F.silu(self.tok_proj_down(h_norm))), p=2, dim=-1)
        k = self.w_k(h_norm).view(bsz, seq_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.w_v(h_norm).view(bsz, seq_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        sal_bias = self.salience_net(h_norm).squeeze(-1)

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
    ) -> torch.Tensor:
        bsz, n_nodes, _ = node_vecs.shape
        p_norm = self.proto_norm(node_vecs)
        q = self.w_q(p_norm).view(bsz, n_nodes, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + torch.clamp(self.geo_beta, 1.0, 24.0) * geo_aff.unsqueeze(1)
        scores = scores + sal_bias.unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(~content_mask.unsqueeze(1).unsqueeze(2), -1e4)
        attn = self.attn_drop(F.softmax(scores, dim=-1))

        geo_ctx = F.normalize(torch.matmul(attn.mean(dim=1), h_space), p=2, dim=-1)
        ctx = torch.matmul(attn, v).permute(0, 2, 1, 3).contiguous().view(bsz, n_nodes, self.attn_dim)
        delta = self.w_o(ctx)
        d_scale = torch.clamp(self.max_norm / delta.norm(dim=-1, keepdim=True).clamp(min=1e-8), max=1.0)
        return (
            torch.clamp(self.geo_val_gate, 0.0, 0.85) * geo_ctx
            + torch.clamp(self.proj_val_gate, 0.0, 1.5) * (delta * d_scale)
        )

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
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

        branch_delta = self.attend_node_vectors(node_vecs, geo_aff, h_space, k, v, sal_bias, content_mask)
        sal_w = F.softmax(sal_bias.masked_fill(~content_only, -1e4), dim=-1)
        sal_weighted_sim = torch.bmm(sal_w.unsqueeze(1), tok_branch_max).squeeze(1)
        lse_sim = torch.logsumexp(10.0 * tok_branch_max.masked_fill(~content_only.unsqueeze(-1), -1e4), dim=1) / 10.0
        tok_route_bonus = (
            torch.clamp(self.tok_maxsim_weight, 0.0, 1.0) * lse_sim
            + torch.clamp(self.tok_route_scale, 0.0, 1.0) * sal_weighted_sim
        )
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

    def refine_leaf_queries(
        self,
        base_q: torch.Tensor,
        leaf_cents: torch.Tensor,
        h_space_single: torch.Tensor,
        k_single: torch.Tensor,
        v_single: torch.Tensor,
        sal_bias_single: torch.Tensor,
        content_mask_single: torch.Tensor,
    ) -> torch.Tensor:
        geo_aff = torch.matmul(leaf_cents, h_space_single.T).unsqueeze(0)
        delta = self.attend_node_vectors(
            leaf_cents.unsqueeze(0),
            geo_aff,
            h_space_single.unsqueeze(0),
            k_single.unsqueeze(0),
            v_single.unsqueeze(0),
            sal_bias_single.unsqueeze(0),
            content_mask_single.unsqueeze(0),
        ).squeeze(0)
        return F.normalize(base_q + torch.clamp(self.leaf_ctx_gate, 0.0, 1.0) * delta, p=2, dim=-1)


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
        use_token_attn: bool = True,
        use_leaf_token_routing: bool = True,
        use_leaf_token_attn: bool = True,
        use_dynamic_proto: bool = True,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.dim = dim
        self.n_branches = root_protos.shape[0]
        self.max_leaves_per_branch = leaf_centroids.shape[1]
        self.use_token_attn = use_token_attn
        self.use_leaf_token_routing = use_leaf_token_routing
        self.use_leaf_token_attn = use_leaf_token_attn

        self.register_buffer("root_protos", torch.tensor(root_protos, dtype=torch.float32))
        self.register_buffer("root_proto_mask", torch.tensor(root_proto_mask, dtype=torch.bool))
        self.register_buffer("branch_summary", torch.tensor(branch_summary, dtype=torch.float32))
        self.register_buffer("leaf_centroids", torch.tensor(leaf_centroids, dtype=torch.float32))
        self.register_buffer("leaf_valid_mask", torch.tensor(leaf_valid_mask, dtype=torch.bool))

        self.root_expert = ResidualMLPExpert(dim, root_hidden, max_norm=0.50, dropout=dropout)
        self.token_cross_attn = (
            PrototypeTokenCrossAttention(
                dim,
                attn_dim=attn_dim,
                n_heads=attn_heads,
                tok_proj_rank=tok_proj_rank,
                dropout=dropout,
                use_dynamic_proto=use_dynamic_proto,
            )
            if use_token_attn
            else None
        )

        self.log_temp = nn.Parameter(torch.tensor(math.log(18.0), dtype=torch.float32))
        self.path_weight = nn.Parameter(torch.tensor(0.18, dtype=torch.float32))
        self.relax_logit = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))
        self.qb_proto_route_w = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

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
