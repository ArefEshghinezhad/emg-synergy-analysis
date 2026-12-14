"""Two-sided within-runner inference. Rows are independent runners, never cycles."""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.stats import binomtest


def holm(p):
    p = np.asarray(p, float)
    if np.any((p < 0) | (p > 1)) or not np.isfinite(p).all():
        raise ValueError("Invalid p-values.")
    i = np.argsort(p, kind="stable")
    result = np.empty_like(p)
    result[i] = np.minimum(1, np.maximum.accumulate(p[i] * np.arange(len(p), 0, -1)))
    return result


def exact_k(d):
    """Exact paired sign-flip test of absolute mean of integer differences.
    Dynamic programming counts all sign assignments without enumerating 2**30 matrices.
    """
    d = np.asarray(d)
    if not np.all(np.isfinite(d)) or not np.array_equal(d, d.astype(int)):
        raise ValueError("Require integer rank differences.")
    obs = abs(int(d.sum()))
    counts = Counter({0: 1})
    for z in np.abs(d.astype(int)):
        nxt = Counter()
        for s, n in counts.items():
            nxt[s + int(z)] += n
            nxt[s - int(z)] += n
        counts = nxt
    return sum(n for s, n in counts.items() if abs(s) >= obs) / 2 ** len(d)


def _paired_arrays(pre, post):
    pre, post = np.asarray(pre, float), np.asarray(post, float)
    if (
        pre.shape != post.shape
        or pre.ndim != 2
        or len(pre) < 2
        or not np.isfinite(pre).all()
        or not np.isfinite(post).all()
    ):
        raise ValueError("Require two complete runner by measure matrices, with at least two pairs.")
    return pre, post, post - pre


def effect_rows(pre, post, cfg):
    """Marginal percentile intervals for the mean paired difference."""
    pre, post, d = _paired_arrays(pre, post)
    n, m = d.shape
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 810]))
    # Resample subjects as intact pairs, same resample across all variables.
    weights = rng.multinomial(n, np.full(n, 1 / n), size=cfg.bootstraps) / n
    lower, upper = np.empty(m), np.empty(m)
    for j in range(0, m, 64):
        cols = slice(j, j + 64)
        lower[cols], upper[cols] = np.percentile(weights @ d[:, cols], [2.5, 97.5], axis=0)
    sd = d.std(axis=0, ddof=1)
    # Repeated decimal values can otherwise yield a nonzero round-off SD.
    sd[np.ptp(d, axis=0) == 0] = 0.0
    mean = d.mean(axis=0)
    dz = np.divide(mean, sd, out=np.full(m, np.nan), where=sd > 0)
    measures = dict(
        pre_mean=pre.mean(0),
        pre_sd=pre.std(0, ddof=1),
        pre_median=np.median(pre, axis=0),
        post_mean=post.mean(0),
        post_sd=post.std(0, ddof=1),
        post_median=np.median(post, axis=0),
        delta_mean=mean,
        delta_sd=sd,
        delta_median=np.median(d, axis=0),
        delta_ci95_low=lower,
        delta_ci95_high=upper,
        dz=dz,
        more=(d > 0).sum(0),
        less=(d < 0).sum(0),
        equal=(d == 0).sum(0),
    )
    return [dict(n_pairs=n, **{name: v[j] for name, v in measures.items()}) for j in range(m)]


def primary(kpre, kpost, cfg):
    kpre, kpost, d = _paired_arrays(kpre, kpost)
    if d.shape[1] != 4:
        raise ValueError("Primary family must contain all four packets.")
    rows = effect_rows(kpre, kpost, cfg)
    p = [exact_k(x) for x in d.T]
    alt = [
        binomtest(int((x > 0).sum()), int((x != 0).sum())).pvalue if np.any(x) else 1.0 for x in d.T
    ]
    for r, p0, ph, ps, psh in zip(rows, p, holm(p), alt, holm(alt)):
        r.update(p_exact=p0, p_holm=ph, p_sign_sensitivity=ps, p_sign_holm=psh)
    return rows


def simultaneous(d, cfg):
    """One maximum-statistic family across secondary contrasts and curve points.
    T = |sum(d)| / sqrt(sum(d^2)); T is monotonic in paired |t| at fixed n.
    Zero vectors receive statistic 0. The same signs apply to every column.
    """
    d = np.asarray(d, float)
    if d.ndim != 2 or d.shape[0] < 2 or not np.isfinite(d).all():
        raise ValueError("Incomplete paired matrix.")
    n, m = d.shape
    denom = np.sqrt(np.sum(d * d, axis=0))
    z = np.divide(d, denom, out=np.zeros_like(d), where=denom > 0)
    observed = np.abs(z.sum(axis=0))
    exhaustive = n <= 15
    draws = (1 << n) if exhaustive else cfg.permutations
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 909]))
    exceed = np.zeros(m, dtype=np.int64)
    maxdist = np.empty(draws)
    tol = 32 * np.finfo(float).eps * max(n, 1)
    for i in range(0, draws, 256):
        end = min(i + 256, draws)
        if exhaustive:
            mask = (np.arange(i, end)[:, None] >> np.arange(n)) & 1
        else:
            mask = rng.integers(0, 2, size=(end - i, n))
        stat = np.abs((2.0 * mask - 1.0) @ z)
        exceed += (stat >= observed - tol).sum(axis=0)
        maxdist[i:end] = stat.max(axis=1)
    extreme = draws - np.searchsorted(np.sort(maxdist), observed - tol, side="left")
    plus = 0 if exhaustive else 1
    return (
        (exceed + plus) / (draws + plus),
        (extreme + plus) / (draws + plus),
        "exact" if exhaustive else "MC_plus_one",
        draws,
    )


def secondary(pre, post, cfg, scalar_count):
    """Return scalar and waveform rows with one shared multiplicity adjustment."""
    pre, post, d = _paired_arrays(pre, post)
    raw, adj, method, draws = simultaneous(d, cfg)
    out = effect_rows(pre[:, :scalar_count], post[:, :scalar_count], cfg)
    # No marginal CI at every time point. Time-course inference uses the joint max test.
    for i in range(scalar_count, d.shape[1]):
        out.append(
            dict(
                n_pairs=len(d),
                pre_mean=pre[:, i].mean(),
                pre_sd=pre[:, i].std(ddof=1),
                post_mean=post[:, i].mean(),
                post_sd=post[:, i].std(ddof=1),
                delta_mean=d[:, i].mean(),
            )
        )
    for i, r in enumerate(out):
        r.update(p_unadjusted=raw[i], p_max=adj[i], n_flips=draws, method=method)
    return out[:scalar_count], out[scalar_count:]
