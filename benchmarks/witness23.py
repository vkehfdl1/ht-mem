from fractions import Fraction
from math import lcm

import numpy as np
import torch
from scipy.optimize import linprog


def dependence(rows: list[list[float]]) -> list[int]:
    matrix = [[Fraction(x) for x in col] for col in zip(*rows, strict=True)]
    matrix.append([Fraction(1)] * len(rows))
    pivots = []
    for col in range(len(rows)):
        i = len(pivots)
        pivot = next((j for j in range(i, len(matrix)) if matrix[j][col]), None)
        if pivot is None:
            continue
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        divisor = matrix[i][col]
        matrix[i] = [x / divisor for x in matrix[i]]
        for j, row in enumerate(matrix):
            if j != i and row[col]:
                matrix[j] = [x - row[col] * v for x, v in zip(row, matrix[i])]
        pivots.append(col)
    if len(pivots) != len(rows) - 1:
        return []
    free = next(j for j in range(len(rows)) if j not in pivots)
    weights = [Fraction(1)] * len(rows)
    for i, col in enumerate(pivots):
        weights[col] = -matrix[i][free]
    scale = lcm(*(v.denominator for v in weights))
    return [int(x * scale) for x in weights]


def obstruction(
    keys: torch.Tensor, order: torch.Tensor, k: int
) -> tuple[list[int], list[int]]:
    rows = keys[order].numpy()
    signs = np.ones(len(rows))
    signs[k:] = -1
    centered = (rows - rows.mean(0)) / np.maximum(rows.std(0), 1e-12)
    design = centered.T * signs
    sides = np.stack((signs > 0, signs < 0))
    residual = np.vstack((design, -design))
    result = linprog(
        np.r_[np.zeros(len(rows)), 1.0],
        A_ub=np.column_stack((residual, -np.ones(len(residual)))),
        b_ub=np.zeros(len(residual)),
        A_eq=np.column_stack((sides, np.zeros(2))),
        b_eq=np.ones(2),
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    if not result.success:
        raise ArithmeticError(result.message)
    if result.fun > 1e-9:
        return [], []
    support = np.flatnonzero(result.x[:-1] > 1e-10)
    ids = order[support].tolist()
    weights = dependence(rows[support].tolist())
    if not weights:
        return [], []
    if weights[0] < 0:
        weights = [-w for w in weights]
    if any(w * int(signs[i]) <= 0 for w, i in zip(weights, support)):
        return [], []
    if min(i for i, w in zip(ids, weights) if w < 0) > max(
        i for i, w in zip(ids, weights) if w > 0
    ):
        return [], []
    return ids, weights
