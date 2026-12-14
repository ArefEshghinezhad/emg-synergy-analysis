"""Condition-symmetric matching inside a frequency representation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import linear_sum_assignment

from .factors import match
from .settings import PHASE


def unit(A):
    d = np.linalg.norm(A, axis=0)
    if np.any(d <= 0):
        raise ValueError("Empty consensus component.")
    return A / d


def assignment_gap(A, B, cols):
    """Loss in total cosine when each selected link is forbidden, one at a time."""
    k = len(cols)
    if k == 1:
        return np.full(1, np.nan)
    S = A.T @ B
    optimum = S[np.arange(k), cols].sum()
    out = []
    for i, j in enumerate(cols):
        tmp = S.copy()
        tmp[i, j] = -np.inf
        row, col = linear_sum_assignment(-tmp)
        out.append(max(0.0, optimum - tmp[row, col].sum()))
    return np.asarray(out)


def consensus(templates):
    """Medoid initialization, unit-length centroids, one-to-one reassignment."""
    n = len(templates)
    total = np.zeros(n)
    for i in range(n):
        for j in range(i + 1, n):
            c = match(templates[i], templates[j])[1].mean()
            total[i] += c
            total[j] += c
    ref = templates[int(np.argmax(total))]
    last = None
    for iteration in range(1, 101):
        order = np.stack([match(ref, w)[0] for w in templates])
        lined = np.stack([w[:, ix] for w, ix in zip(templates, order)])
        ref = unit(lined.mean(axis=0))
        if last is not None and np.array_equal(last, order):
            return ref, order, lined, iteration
        last = order
    raise ValueError("Unstable component matching. Inspect the rank and data.")


@dataclass
class Aligned:
    ids: list
    conditions: tuple
    W: np.ndarray  # runner x condition x 8 x K
    C: np.ndarray  # runner x condition x 101 x K, averaged within runner/condition
    order: np.ndarray  # runner x condition x K, zero-based original index
    paired_cos: np.ndarray  # runner x K
    gap: np.ndarray  # runner x K
    loo_cos: np.ndarray  # runner x K, paired template vs other runners at fixed labels
    ref: np.ndarray
    iterations: int


def align(fits, ids, conditions):
    """Match conditions within each runner, then the symmetric mean across runners.
    Labels depend on spatial factors, never on the magnitude or direction of change.
    Ties in the order of labels are resolved by index after sorting by grand peak.
    """
    paired = len(conditions) == 2
    if paired and tuple(conditions) != ("Pre", "Post"):
        raise ValueError("Use Pre, Post order.")
    templates, preorders, cosines, gaps = [], [], [], []
    for rid in ids:
        first = fits[rid, conditions[0]].W
        k = first.shape[1]
        if paired:
            second = fits[rid, conditions[1]].W
            # Choose anchor by content rather than by condition, even in assignment ties.
            swap = second.tobytes() < first.tobytes()
            anchor, other = (second, first) if swap else (first, second)
            link, similarity = match(anchor, other)
            gap = assignment_gap(anchor, other, link)
            templates.append(unit(anchor + other[:, link]))
            preorders.append([link, np.arange(k)] if swap else [np.arange(k), link])
        else:
            similarity = gap = np.full(k, np.nan)
            templates.append(first)
            preorders.append([np.arange(k)])
        cosines.append(similarity)
        gaps.append(gap)
    ref, perm, lined, iterations = consensus(np.stack(templates))
    n = len(ids)
    W = np.empty((n, len(conditions), 8, k))
    C = np.empty((n, len(conditions), len(PHASE), k))
    orders = np.empty((n, len(conditions), k), dtype=int)
    loo = np.full((n, k), np.nan)
    for i, rid in enumerate(ids):
        if n > 1:
            other_template = unit(np.delete(lined, i, axis=0).mean(axis=0))
            loo[i] = np.clip((lined[i] * other_template).sum(axis=0), 0, 1)
        for j, cond in enumerate(conditions):
            fit = fits[rid, cond]
            p = preorders[i][j][perm[i]]
            orders[i, j] = p
            W[i, j] = fit.W[:, p]
            C[i, j] = fit.C.mean(axis=0)[:, p]
    sort = np.argsort(C.mean(axis=(0, 1)).argmax(axis=0), kind="stable")
    cosines = np.take_along_axis(np.stack(cosines), perm, axis=1)
    gaps = np.take_along_axis(np.stack(gaps), perm, axis=1)
    return Aligned(
        ids,
        tuple(conditions),
        W[..., sort],
        C[..., sort],
        orders[..., sort],
        cosines[:, sort],
        gaps[:, sort],
        loo[:, sort],
        ref[:, sort],
        iterations,
    )


def temporal(C):
    """C is phase x rank. Phase integrals are divided by 100.
    Total time above half-max can include disjoint bursts.
    Center of activity uses circular moments to handle bursts near cycle edges.
    """
    peak = np.max(C, axis=0)
    area = trapezoid(C, PHASE, axis=0)
    if np.any(area <= 0):
        raise ValueError("Empty temporal profile.")
    diff = C - peak / 2
    left, right = diff[:-1], diff[1:]
    crosses = (left > 0) != (right > 0)
    fraction = np.divide(
        np.maximum(left, right), np.abs(left - right), out=np.zeros_like(left), where=crosses
    )
    duration = np.sum(
        (((left > 0) & (right > 0)).astype(float) + fraction) * np.diff(PHASE)[:, None], axis=0
    )
    z = trapezoid(C * np.exp(2j * np.pi * PHASE / 100)[:, None], PHASE, axis=0) / area
    circular = np.where(np.abs(z) > 1e-8, (np.angle(z) * 100 / (2 * np.pi)) % 100, np.nan)
    return dict(
        mean_C=area / 100,
        peak_C=peak,
        above_half_pct=duration,
        peak_at_pct=PHASE[C.argmax(axis=0)],
        circular_center_pct=circular,
        circular_strength=np.abs(z),
    )


def phase_summary(C, toe_pct):
    """Descriptive means from a cycle's observed toe-off time, no fixed split."""
    if not 0 < toe_pct < 100:
        raise ValueError("Toe-off must be internal to cycle.")
    y = np.array([np.interp(toe_pct, PHASE, ch) for ch in C.T])
    mask = PHASE < toe_pct
    contact = trapezoid(np.vstack((C[mask], y)), x=np.r_[PHASE[mask], toe_pct], axis=0)
    swing = trapezoid(C, x=PHASE, axis=0) - contact
    return contact / toe_pct, swing / (100 - toe_pct)
