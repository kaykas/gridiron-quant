"""Proper probabilistic scoring rules for fantasy forecast and rank evaluation.

100% Python standard library (zero numpy/scipy).

Implemented rules:
  - ``crps_from_samples``: exact O(M log M) Continuous Ranked Probability Score
    from an empirical Monte Carlo ensemble.
  - ``brier_score``: proper binary Brier score mean((p - y)^2).
  - ``binary_log_loss``: epsilon-clipped binary log-loss (ignorance score).
  - ``ranked_probability_score``: discrete Ranked Probability Score over
    ordered finish ranks 1..K.
  - ``pit_value``: Probability Integral Transform empirical CDF value with
    mid-rank tie handling.
  - ``interval_coverage``: empirical central-interval coverage and mean width.
  - ``mc_se``: binomial Monte Carlo standard error sqrt(p*(1-p)/N).
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence


def mc_se(prob: float, n_sims: int) -> float:
    """Binomial Monte Carlo standard error sqrt(p * (1 - p) / N)."""
    if n_sims <= 0:
        return float("nan")
    p = min(1.0, max(0.0, float(prob)))
    return math.sqrt(p * (1.0 - p) / n_sims)


def crps_from_samples(samples: Sequence[float], actual: float) -> float:
    """Exact O(M log M) Continuous Ranked Probability Score from empirical draws.

    Uses the identity:
        CRPS(F_M, y) = (1/M) sum_i |x_i - y| - (1/(2 M^2)) sum_{i,j} |x_i - x_j|
    where for sorted samples x_0 <= x_1 <= ... <= x_{M-1}:
        (1/(2 M^2)) sum_{i,j} |x_i - x_j| = (1/M^2) sum_{i=0}^{M-1} (2*i - M + 1) * x_i.
    """
    m = len(samples)
    if m == 0:
        raise ValueError("crps_from_samples requires at least one sample")
    if not math.isfinite(actual):
        raise ValueError(f"actual must be finite, got {actual!r}")
    xs = sorted(float(x) for x in samples)
    if not (math.isfinite(xs[0]) and math.isfinite(xs[-1])):
        raise ValueError("all samples must be finite")
    term1 = math.fsum(abs(x - actual) for x in xs) / m
    term2 = math.fsum((2 * i - m + 1) * x for i, x in enumerate(xs)) / (m * m)
    return max(0.0, term1 - term2)


def brier_score(probs: Sequence[float], outcomes: Sequence[float]) -> float:
    """Proper binary Brier score: mean((p - y)^2). Lower is better."""
    if len(probs) != len(outcomes):
        raise ValueError("probs and outcomes must have equal length")
    if not probs:
        raise ValueError("brier_score requires at least one observation")
    sq_errs = []
    for p, y in zip(probs, outcomes):
        pf = float(p)
        yf = float(y)
        if not (0.0 <= pf <= 1.0):
            raise ValueError(f"probability out of [0, 1]: {p!r}")
        if not (0.0 <= yf <= 1.0):
            raise ValueError(f"outcome out of [0, 1]: {y!r}")
        sq_errs.append((pf - yf) ** 2)
    return math.fsum(sq_errs) / len(sq_errs)


def binary_log_loss(
    probs: Sequence[float],
    outcomes: Sequence[float],
    *,
    eps: float = 1e-15,
) -> float:
    """Proper binary log-loss (ignorance score) with symmetric probability clipping."""
    if len(probs) != len(outcomes):
        raise ValueError("probs and outcomes must have equal length")
    if not probs:
        raise ValueError("binary_log_loss requires at least one observation")
    if not (0.0 < eps < 0.5):
        raise ValueError(f"eps must be in (0, 0.5), got {eps!r}")
    losses = []
    for p, y in zip(probs, outcomes):
        pf = min(1.0 - eps, max(eps, float(p)))
        yf = float(y)
        if not (0.0 <= yf <= 1.0):
            raise ValueError(f"outcome out of [0, 1]: {y!r}")
        losses.append(-(yf * math.log(pf) + (1.0 - yf) * math.log(1.0 - pf)))
    return math.fsum(losses) / len(losses)


def ranked_probability_score(
    rank_probs: Sequence[float] | Mapping[int, float],
    actual_rank: int,
    *,
    normalized: bool = True,
) -> float:
    """Proper discrete Ranked Probability Score (RPS) over ordered ranks 1..K."""
    if isinstance(rank_probs, Mapping):
        if not rank_probs:
            raise ValueError("rank_probs must be non-empty")
        k_max = max(rank_probs.keys())
        probs = [float(rank_probs.get(r, 0.0)) for r in range(1, k_max + 1)]
    else:
        probs = [float(p) for p in rank_probs]
    k = len(probs)
    if k < 2:
        raise ValueError("ranked_probability_score requires at least 2 ranks")
    if not (1 <= actual_rank <= k):
        raise ValueError(f"actual_rank must be in 1..{k}, got {actual_rank}")
    total_mass = math.fsum(probs)
    if abs(total_mass - 1.0) > 1e-4:
        raise ValueError(f"rank_probs must sum to 1.0 (got {total_mass:.6f})")

    cdf_p = 0.0
    sq_sum = 0.0
    for r in range(1, k):
        cdf_p += probs[r - 1]
        cdf_o = 1.0 if actual_rank <= r else 0.0
        sq_sum += (cdf_p - cdf_o) ** 2
    return sq_sum / (k - 1) if normalized else sq_sum


def pit_value(samples: Sequence[float], actual: float) -> float:
    """Probability Integral Transform value with mid-rank tie handling."""
    m = len(samples)
    if m == 0:
        raise ValueError("pit_value requires at least one sample")
    if not math.isfinite(actual):
        raise ValueError(f"actual must be finite, got {actual!r}")
    less = 0
    equal = 0
    for x in samples:
        xf = float(x)
        if xf < actual:
            less += 1
        elif xf == actual:
            equal += 1
    return (less + 0.5 * equal) / m


def interval_coverage(
    samples_list: Sequence[Sequence[float]],
    actuals: Sequence[float],
    *,
    alpha: float = 0.80,
) -> dict[str, float]:
    """Compute empirical central-interval coverage and mean interval width."""
    if len(samples_list) != len(actuals):
        raise ValueError("samples_list and actuals must have equal length")
    if not samples_list:
        raise ValueError("interval_coverage requires at least one observation")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")

    lo_q = (1.0 - alpha) / 2.0
    hi_q = 1.0 - lo_q
    hits = 0
    widths = []
    for samples, y in zip(samples_list, actuals):
        xs = sorted(float(x) for x in samples)
        m = len(xs)
        if m == 0:
            raise ValueError("empty sample sequence in interval_coverage")
        lo = xs[min(m - 1, max(0, int(math.floor(lo_q * (m - 1)))))]
        hi = xs[min(m - 1, max(0, int(math.ceil(hi_q * (m - 1)))))]
        if lo <= y <= hi:
            hits += 1
        widths.append(hi - lo)
    return {
        "nominal": alpha,
        "empirical_coverage": hits / len(actuals),
        "mean_width": math.fsum(widths) / len(widths),
        "n": float(len(actuals)),
    }
