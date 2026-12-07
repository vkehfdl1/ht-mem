import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ht_mem.math_ops import l2_normalize_np, resolve_device


class ReTreeverTree(nn.Module):
    def __init__(self, dim: int, depth: int = 8, asymmetric: bool = False):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.asymmetric = asymmetric
        self.n_internal = (1 << depth) - 1
        self.n_leaves = 1 << depth
        self.q_proj = nn.Linear(dim, self.n_internal, bias=True)
        nn.init.normal_(self.q_proj.weight, std=0.05)
        nn.init.zeros_(self.q_proj.bias)
        if asymmetric:
            self.d_proj = nn.Linear(dim, self.n_internal, bias=True)
            nn.init.normal_(self.d_proj.weight, std=0.05)
            nn.init.zeros_(self.d_proj.bias)
        else:
            self.d_proj = None
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.0), dtype=torch.float32))

    def level_probs(self, x: torch.Tensor, is_query: bool = True, target_depth: int | None = None) -> torch.Tensor:
        d_lim = self.depth if target_depth is None else min(target_depth, self.depth)
        proj = self.q_proj if (is_query or self.d_proj is None) else self.d_proj
        logits = proj(x)
        log_l = F.logsigmoid(logits)
        log_r = F.logsigmoid(-logits)
        log_cur = torch.zeros((x.shape[0], 1), device=x.device, dtype=x.dtype)
        for lvl in range(d_lim):
            s = (1 << lvl) - 1
            e = (1 << (lvl + 1)) - 1
            log_cur = torch.stack([log_cur + log_l[:, s:e], log_cur + log_r[:, s:e]], dim=2).reshape(x.shape[0], -1)
        return torch.exp(log_cur)


class ReTreeverTrainer:
    def __init__(self, dim: int, depth: int = 8, asymmetric: bool = False, seed: int = 42, device: str = "auto"):
        self.dim = dim
        self.depth = depth
        self.asymmetric = asymmetric
        self.seed = seed
        self.device = resolve_device(device)
        torch.manual_seed(seed)
        self.model = ReTreeverTree(dim=dim, depth=depth, asymmetric=asymmetric).to(self.device)
        self.doc_leaf_probs: torch.Tensor | None = None

    def fit(
        self,
        doc_embs: np.ndarray,
        train_q_embs: np.ndarray,
        train_pos_lists: list[list[int]],
        val_q_embs: np.ndarray | None = None,
        val_pos_lists: list[list[int]] | None = None,
        epochs: int = 24,
        batch_size: int = 32,
        lr: float = 5e-3,
    ) -> "ReTreeverTrainer":
        rng = np.random.default_rng(self.seed)
        k_t = torch.from_numpy(l2_normalize_np(doc_embs)).to(self.device)
        q_t = torch.from_numpy(l2_normalize_np(train_q_embs)).to(self.device)
        vq_t = torch.from_numpy(l2_normalize_np(val_q_embs)).to(self.device) if val_q_embs is not None else None
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-2)
        best_val = -1.0
        best_st = copy.deepcopy(self.model.state_dict())

        for _ in range(epochs):
            self.model.train()
            perm = rng.permutation(len(train_q_embs))
            for start in range(0, len(train_q_embs), batch_size):
                b_idx = perm[start : start + batch_size]
                pos_pick = [train_pos_lists[int(i)][int(rng.integers(0, len(train_pos_lists[int(i)])))] for i in b_idx]
                neg_pick = rng.integers(0, len(doc_embs), size=max(32, len(b_idx) * 2))
                pool = np.unique(np.concatenate([np.asarray(pos_pick), neg_pick]))
                pmap = {int(d): idx for idx, d in enumerate(pool)}
                targets = torch.tensor([pmap[int(d)] for d in pos_pick], dtype=torch.long, device=self.device)
                d_lvl = int(rng.integers(max(3, self.depth - 3), self.depth + 1)) if rng.random() < 0.5 else self.depth

                opt.zero_grad(set_to_none=True)
                pq = F.normalize(self.model.level_probs(q_t[b_idx], is_query=True, target_depth=d_lvl), p=2, dim=-1)
                pd = F.normalize(self.model.level_probs(k_t[pool], is_query=False, target_depth=d_lvl), p=2, dim=-1)
                sc = torch.exp(self.model.log_scale).clamp(4.0, 48.0)
                loss = F.cross_entropy(torch.mm(pq, pd.T) * sc, targets)
                loss.backward()
                opt.step()

            if vq_t is not None and val_pos_lists is not None:
                self.model.eval()
                with torch.no_grad():
                    pq_v = F.normalize(self.model.level_probs(vq_t, is_query=True), p=2, dim=-1)
                    pd_list = [F.normalize(self.model.level_probs(k_t[s : s + 1024], is_query=False), p=2, dim=-1) for s in range(0, len(doc_embs), 1024)]
                    sc_v = torch.mm(pq_v, torch.cat(pd_list, dim=0).T)
                    hits = [
                        len(set(ps) & set(torch.topk(sc_v[i], k=min(10, len(doc_embs))).indices.cpu().tolist()))
                        / float(min(10, len(ps)))
                        for i, ps in enumerate(val_pos_lists)
                    ]
                    vs = float(np.mean(hits))
                    if vs > best_val:
                        best_val = vs
                        best_st = copy.deepcopy(self.model.state_dict())

        self.model.load_state_dict(best_st)
        self.model.eval()
        with torch.no_grad():
            pd_list = [F.normalize(self.model.level_probs(k_t[s : s + 1024], is_query=False), p=2, dim=-1) for s in range(0, len(doc_embs), 1024)]
            self.doc_leaf_probs = torch.cat(pd_list, dim=0)
        return self

    @torch.no_grad()
    def score_queries(self, q_embs: np.ndarray) -> np.ndarray:
        self.model.eval()
        q_t = torch.from_numpy(l2_normalize_np(q_embs)).to(self.device)
        pq = F.normalize(self.model.level_probs(q_t, is_query=True), p=2, dim=-1)
        return torch.mm(pq, self.doc_leaf_probs.T).cpu().numpy()
