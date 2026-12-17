import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.prepare24 import prepare
from ht_mem import MultiViewTreeHead

OUT = Path(os.environ["TRACK25_OUT"])
ENCODE = MultiViewTreeHead.encode_views


class Trace:
    def __init__(self) -> None:
        self.step = 0
        self.events: list[dict[str, float]] = []
        self.first: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    @torch.no_grad()
    def record(
        self,
        head: MultiViewTreeHead,
        cls: torch.Tensor,
        hidden: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        if self.first is None:
            self.first = (cls.detach(), hidden.detach(), mask.detach())
        cls, hidden, mask = self.first
        was_training = head.training
        head.eval()
        y = ENCODE(head, cls, hidden, mask)
        if not isinstance(y, torch.Tensor):
            raise TypeError("Expected view matrix")
        logits, _ = head._view_inputs(hidden, mask)
        probs = logits.softmax(-1)
        peak = probs.amax(-1)
        entropy = -(probs * probs.clamp_min(1e-30).log()).sum(-1)
        attention = (probs - probs.mean(2, keepdim=True)).norm(dim=-1)
        spread = (y - y.mean(1, keepdim=True)).norm(dim=-1).amax(1)
        self.events.append(
            {
                "step": self.step,
                "radius": float(spread.median()),
                "attention_spread": float(attention.mean()),
                "peak": float(peak.mean()),
                "entropy": float(entropy.mean()),
                "cls_mass": float(probs[..., 0].mean()),
                "live_tokens": float(mask.sum(1).float().mean()),
                "output_norm": float(head.w_o.weight.norm()),
                "query_norm": float(head.w_q.weight.norm()),
                "key_norm": float(head.w_k.weight.norm()),
                "scale": float(head.code_scale),
                "common_shift": float((y.mean(1) - cls).norm(dim=1).mean()),
            }
        )
        head.train(was_training)


@contextmanager
def observe() -> Iterator[list[Trace]]:
    traces: list[Trace] = []

    def traced(
        head: MultiViewTreeHead,
        cls: torch.Tensor,
        hidden: torch.Tensor,
        mask: torch.Tensor,
        return_delta_norm: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if head.training:
            if not traces or traces[-1].first is None:
                traces.append(Trace())
            active = traces[-1]
            if active.step in (0, 1, 2, 4, 8, 16, 26, 39, 52, 65, 77):
                active.record(head, cls, hidden, mask)
            active.step += 1
        elif traces and traces[-1].first is not None:
            traces[-1].record(head, cls, hidden, mask)
            traces[-1].first = None
        return ENCODE(head, cls, hidden, mask, return_delta_norm)

    with patch.object(MultiViewTreeHead, "encode_views", traced):
        yield traces


def main(dim: int) -> None:
    with observe() as traces:
        prepare(dim)
    if len(traces) != 3 or any(t.step != 78 for t in traces):
        raise ValueError([t.step for t in traces])
    (OUT / f"trace-{dim}.json").write_text(
        json.dumps([t.events for t in traces], indent=2, allow_nan=False) + "\n"
    )
    print("TRACE_DONE", dim, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
