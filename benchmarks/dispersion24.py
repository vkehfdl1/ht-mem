import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from benchmarks.prepare23 import NAMES
from benchmarks.run_track21 import SEEDS


@torch.no_grad()
def run(dim: int) -> None:
    torch.set_num_threads(1)
    root = Path(os.environ["RUN_TMP"])
    out = Path(os.environ["TRACK24_OUT"])
    results = {}
    for name in NAMES:
        data = torch.load(root / f"{dim}-{name}.pt", weights_only=True)
        keys = normalize(data[0].double())
        norm = keys.norm(dim=1).max()
        panel = []
        for seed in SEEDS:
            y, temperature = torch.load(
                root / f"{dim}-{name}-{seed}.pt", weights_only=True
            )
            y = normalize(y, dim=-1)
            beta = float(temperature.exp().clamp(1, 32))
            for offset in range(0, len(y), 32):
                batch = y[offset : offset + 32]
                mean = batch.mean(1)
                residual = (batch - mean[:, None]) * norm
                radius = residual.norm(dim=2).amax(1)
                gram = residual @ residual.transpose(1, 2)
                variance = gram.abs().sum(2).amax(1) / batch.shape[1]
                width = torch.minimum(
                    radius * (beta * radius).tanh(),
                    variance * (beta * radius).expm1() / radius.clamp_min(1e-30),
                )
                top = (mean @ keys.T).topk(11).values
                gaps = -top.diff(dim=1)
                cosine = (batch.shape[1] * mean.square().sum(1) - 1) / (
                    batch.shape[1] - 1
                )
                for j in range(len(batch)):
                    panel.append(
                        {
                            "seed": seed,
                            "qid": data[3][offset + j],
                            "cosine": float(cosine[j]),
                            "width": float(width[j]),
                            "boundary": float(gaps[j, -1]),
                            "smallest": float(gaps[j].min()),
                        }
                    )
        with (out / f"{dim}-{name}-dispersion.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(panel[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(panel)
        results[name] = {
            "rows": len(panel),
            "pair_cosine_median": float(np.median([r["cosine"] for r in panel])),
            "width_median": float(np.median([r["width"] for r in panel])),
            "boundary_median": float(np.median([r["boundary"] for r in panel])),
            "set_certified": sum(r["boundary"] > r["width"] + 1e-9 for r in panel),
            "order_certified": sum(r["smallest"] > r["width"] + 1e-9 for r in panel),
        }
    (out / f"dispersion-{dim}.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print("DISPERSION", dim, results)


if __name__ == "__main__":
    run(int(sys.argv[1]))
