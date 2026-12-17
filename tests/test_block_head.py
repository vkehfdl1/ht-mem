import torch
from torch.nn import functional as F

from ht_mem.block_head import BlockAffineHead, BlockKeys


def test_relabeling_and_repacking_do_not_change_scores() -> None:
    torch.manual_seed(42)
    head = BlockAffineHead(5, 3)
    queries = torch.randn(4, 5)
    docs = F.normalize(torch.randn(7, 3))
    groups = torch.tensor([4, 9, 4, 7, 4, 4, 9])
    order = torch.tensor([4, 6, 0, 3, 5, 1, 2])
    baseline = head(queries, BlockKeys(docs, groups))
    scores = head(queries, BlockKeys(docs[order], 10 - groups[order]))
    torch.testing.assert_close(scores, baseline[:, order])


def test_shared_head_can_separate_identical_keys_in_distinct_contexts() -> None:
    torch.manual_seed(42)
    keys = torch.tensor([[1.0, 0], [1, 0], [0, 1], [0, -1]])
    queries = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    targets = torch.tensor([0, 1])
    split = BlockKeys(keys, torch.tensor([0, 1, 0, 1]))
    flat = BlockKeys(keys, torch.zeros(4, dtype=torch.long))
    head = BlockAffineHead(2, 2, hidden=16)
    opt = torch.optim.AdamW(head.parameters(), lr=0.03)
    for _ in range(60):
        opt.zero_grad()
        F.cross_entropy(head(queries, split), targets).backward()
        opt.step()
    torch.testing.assert_close(head(queries, split).argmax(dim=1), targets)
    scores = head(queries, flat)
    torch.testing.assert_close(scores[:, 0], scores[:, 1])


def test_projection_reproduces_full_row_rank_and_averages_duplicates() -> None:
    keys = torch.tensor([[1.0], [1.0], [-1.0]], dtype=torch.double)
    evidence = torch.tensor([[0.0, 2, -1], [3.0, 5, 0]], dtype=torch.double)
    split = BlockKeys(keys, torch.tensor([1, 2, 1]))
    flat = BlockKeys(keys, torch.tensor([0, 0, 0]))
    torch.testing.assert_close(split.project(evidence), evidence)
    expected = torch.tensor([[1.0, 1, -1], [4.0, 4, 0]], dtype=torch.double)
    torch.testing.assert_close(flat.project(evidence), expected)
