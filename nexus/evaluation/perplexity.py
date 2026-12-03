"""Perplexity calculation helper with numeric safety checks."""

import math


def compute_perplexity(mean_cross_entropy: float) -> float | None:
    """Compute natural-base perplexity `exp(mean_cross_entropy)` when mathematically valid.

    Valid only when `mean_cross_entropy` is a finite natural-log (base e) token-level
    cross-entropy value below float64 overflow threshold.
    """
    if not math.isfinite(mean_cross_entropy) or mean_cross_entropy < 0.0:
        return None
    if mean_cross_entropy > 700.0:
        return None
    return math.exp(mean_cross_entropy)
