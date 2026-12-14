"""Nonnegative factorization, model order and internal sensitivity analysis."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment, nnls
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning


def normalize(W, H):
    d = np.linalg.norm(W, axis=0)
    if np.any(d <= 0) or np.any(H.max(axis=(0, 1)) <= 0):
        raise ValueError("Inactive factor.")
    return W / d, H * d


def vaf(x, y):
    x = np.reshape(x, (-1, x.shape[-1]))
    y = np.reshape(y, x.shape)
    denom = np.sum(x * x, axis=0)
    num = np.sum((x - y) ** 2, axis=0)
    if np.any(denom <= 0):
        raise ValueError("VAF undefined for zero-energy channels.")
    return float(100 * (1 - num.sum() / denom.sum())), 100 * (1 - num / denom)


def match(ref, other):
    """Optimal permutation for unit Euclidean norm weight columns."""
    if ref.shape != other.shape:
        raise ValueError("Cannot match unequal ranks.")
    cost = np.clip(ref.T @ other, 0, 1)
    i, j = linear_sum_assignment(-cost)
    return j, cost[i, j]


@dataclass
class Fit:
    W: np.ndarray  # channel x rank, columns of norm 1
    C: np.ndarray  # cycle x phase x rank
    vaf: float
    local: np.ndarray
    rmse: float
    method: str
    starts: int
    success: int
    limit: int
    iterations: int
    stability: np.ndarray
    seed_best: int | None


def fit(x, k, cfg, starts=None):
    """Fit cycle x phase x muscle, keeping cycle boundaries for C."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or not np.isfinite(x).all() or np.any(x < 0) or np.any(x.max(axis=(0, 1)) <= 0):
        raise ValueError("Supply finite, nonnegative envelopes for every muscle.")
    cycles, points, m = x.shape
    if not 1 <= k <= m:
        raise ValueError("Invalid rank.")
    v = np.ascontiguousarray(x.reshape(-1, m))
    if k == m:
        # This is an algebraic ceiling, never treated as evidence for m synergies.
        return Fit(
            np.eye(m),
            x.copy(),
            100.0,
            np.full(m, 100.0),
            0.0,
            "identity_ceiling",
            0,
            0,
            0,
            0,
            np.full(k, np.nan),
            None,
        )
    if k == 1:
        # For a nonnegative data matrix, the dominant singular pair can be taken nonnegative.
        _, _, vt = np.linalg.svd(v, full_matrices=False)
        W = np.abs(vt[0, :, None])
        C = (v @ W).reshape(cycles, points, k)
        W, C = normalize(W, C)
        y = C @ W.T
        global_, local = vaf(x, y)
        return Fit(
            W,
            C,
            global_,
            local,
            float(np.sqrt(np.mean((y - x) ** 2))),
            "SVD_rank_one",
            0,
            0,
            0,
            0,
            np.array([np.nan]),
            None,
        )
    n = cfg.starts if starts is None else starts
    # Equal starting schedule for the same rank, with no dependence on condition or file order.
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, k]))
    best_sse = np.inf
    accepted = []
    limit = 0
    for seed in rng.integers(0, 2**31 - 1, size=n):
        model = NMF(
            n_components=k,
            init="random",
            solver="cd",
            beta_loss="frobenius",
            tol=cfg.tolerance,
            max_iter=cfg.max_iter,
            random_state=int(seed),
            shuffle=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            raw_H = model.fit_transform(v)
        if model.n_iter_ >= cfg.max_iter:
            limit += 1
            continue
        A = model.components_.T
        if not np.isfinite(raw_H).all() or not np.isfinite(A).all():
            continue
        try:
            A, H = normalize(A, raw_H.reshape(cycles, points, k))
        except ValueError:
            continue
        sse = float(np.sum((x - H @ A.T) ** 2))
        if not np.isfinite(sse):
            continue
        accepted.append(A)
        if sse < best_sse:
            W, C, best_sse = A, H, sse
            best_i, best_seed = len(accepted) - 1, int(seed)
            steps = int(model.n_iter_)
    if not accepted:
        raise ValueError(
            f"No converged nondegenerate solution at k={k} in {n} starts. Increase max_iter or inspect the signals."
        )
    other = [match(W, a)[1] for i, a in enumerate(accepted) if i != best_i]
    stability = np.median(other, axis=0) if other else np.full(k, np.nan)
    global_, local = vaf(x, C @ W.T)
    return Fit(
        W,
        C,
        global_,
        local,
        float(np.sqrt(best_sse / x.size)),
        "NMF_CD",
        n,
        len(accepted),
        limit,
        steps,
        stability,
        best_seed,
    )


def ranks(x, cfg):
    return {k: fit(x, k, cfg) for k in range(1, x.shape[-1] + 1)}


def rule(curve):
    """Uncentered VAF in percent. No artificial last increment."""
    kmax = max(curve)
    gains = {k: (curve[k + 1].vaf - f.vaf if k < kmax else np.nan) for k, f in curve.items()}

    def first(predicate):
        return next((k for k in sorted(curve) if predicate(k, curve[k])), None)

    k90 = first(lambda k, f: f.vaf >= 90)
    k90_local = first(lambda k, f: f.vaf >= 90 and f.local.min() >= 75)
    k95 = first(lambda k, f: f.vaf >= 95)
    k95_gain = first(lambda k, f: f.vaf >= 95 and k < kmax and 0 <= gains[k] < 1.0)
    return dict(
        k90=k90,
        k90_local75=k90_local,
        k95=k95,
        k95_next_lt1=k95_gain,
        at_ceiling=k90 == kmax,
        nonmonotone=any(g < -1e-6 for g in gains.values()),
    ), gains


def common_rank(choices, cfg, curves=None):
    if cfg.common_k is not None:
        return cfg.common_k
    if cfg.rank_rule == "coverage":
        # Use actual VAF at each candidate rank. Local VAF need not be monotone.
        if not curves or len(curves) != len(choices):
            raise ValueError("One curve per recording required.")
        for k in range(1, 8):
            accepted = sum(q[k].vaf >= 90 and q[k].local.min() >= 75 for q in curves)
            if 10 * accepted >= 9 * len(curves):
                return k
        return None
    # Modal individual k90 in that representation, smallest mode in a tie.
    # When the mode is the identity ceiling, no group structures are inferred.
    k = int(np.argmax(np.bincount(choices)))
    return k if k < 8 else None


def cycle_stability(x, reference, cfg):
    """Internal leave-one-cycle-out diagnostic at fixed K and scale.
    W is re-estimated without the cycle. C for the omitted cycle is obtained
    by nonnegative projection. This is not external predictive validation.
    """
    k = reference.W.shape[1]
    if cfg.jackknife_starts == 0 or len(x) < 2:
        return []
    details = []
    for i in range(len(x)):
        train = np.delete(x, i, axis=0)
        try:
            sol = fit(train, k, cfg, starts=cfg.jackknife_starts)
            order, cs = match(reference.W, sol.W)
            basis = np.ascontiguousarray(sol.W[:, order])
            C = np.stack([nnls(basis, target, maxiter=100 * k)[0] for target in x[i]])
            q, _ = vaf(x[i], C @ basis.T)
            details.append((cs, q, ""))
        except (ValueError, RuntimeError) as e:
            details.append((np.full(k, np.nan), np.nan, str(e)))
    return details
