import math

import numpy as np
import torch
from torch.nn.functional import normalize


@torch.no_grad()
def tangent_views(
    center: torch.Tensor,
    evidence: torch.Tensor,
    *,
    pairs: int = 16,
    radius: float = 0.25,
) -> tuple[torch.Tensor, int]:
    if center.ndim != 1 or evidence.ndim != 2 or evidence.shape[1] != len(center):
        raise ValueError("Expected a center vector and compatible evidence rows")
    if not 0 < pairs < len(center) or not 0 < radius < 1:
        raise ValueError("Invalid pair count or radius")
    if not torch.isfinite(evidence).all() or not 1e-10 < center.norm() < math.inf:
        raise ValueError("Expected finite evidence and a nonzero finite center")
    q = normalize(center.double(), dim=0)
    frame = q.new_empty((pairs + 1, len(q)))
    frame[0] = q
    count = 0
    for row in evidence.double():
        basis = frame[: count + 1]
        v = row - (basis @ row) @ basis
        v = v - (basis @ v) @ basis
        length = v.norm()
        if length <= 1e-9 * max(1.0, float(row.norm())):
            continue
        count += 1
        frame[count] = v / length
        if count == pairs:
            break
    shifts = frame[1 : count + 1] * radius
    base = math.sqrt(1 - radius**2) * q
    padding = q.expand(2 * (pairs - count), -1)
    return torch.cat((base + shifts, base - shifts, padding)), count


@torch.no_grad()
def residual_views(
    center: torch.Tensor, specialized: torch.Tensor, *, radius: float = 0.25
) -> tuple[torch.Tensor, int]:
    if specialized.ndim != 2 or specialized.shape[0] % 2:
        raise ValueError("Expected an even number of specialized views")
    if not torch.isfinite(specialized).all():
        raise ValueError("Expected finite views")
    pairs = len(specialized) // 2
    views = normalize(specialized.detach().double().cpu(), dim=-1)
    residual = views - views.mean(0)
    _, spectrum, vectors = np.linalg.svd(residual.numpy(), full_matrices=False)
    axes = torch.from_numpy(vectors[spectrum > 1e-8][:pairs])
    return tangent_views(center.cpu(), axes, pairs=pairs, radius=radius)
