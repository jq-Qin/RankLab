"""Analytic plan for a batch, followed by online repair feedback.

All coefficients affect runtime only. No routing decision enters a numerical comparison.
Predicted costs use rough nanosecond units, not measurements of the user's CPU.
"""

from dataclasses import dataclass
from math import ceil, comb


def _miss(c, k, q):
    """Chance that fewer than k out of c old slots survive independent replacement."""
    return sum(comb(c, j) * (1 - q) ** j * q ** (c - j) for j in range(k))


def _pair(d):
    return d / 62.0 + 0.48


def choose(n, m, d, k, steps, first_rate, clustering, budget):
    """Choose a persistent state and the size of a reserve. Never time rival answers."""
    full = m * _pair(d) + 18 * k
    if steps == 1 or budget < 20 * n:
        return "mixed", 0
    if clustering:
        # At convergence the first winner is typically still competitive, even when moved.
        return ("guard", 1) if m >= 48 and full * n > 180000 else ("mixed", 0)
    p = first_rate
    best = (full, "mixed", 0)
    if 4 * n * m <= budget:
        cache = m * (p * (d / 62.0 + 1.3) + 1.70) + 24000 / n + 18 * k
        best = min(best, (cache, "cache", 0))
    # Effective exposure, calibrated on synthetic workloads. New winners can replenish lost slots.
    q = 1 - (1 - p) ** min(2.15, steps / 2.0)
    # Under rare updates early failures cost a second small, poorly utilized GEMM.
    if 0 < p < 0.06:
        q = max(q, min(0.15, 4 * p))
    for c in range(k, min(16, m, k + 6) + 1):
        if n * (12 * c + 8) > budget:
            break
        reset = _miss(c, k, q)
        update = p * (full + c * (10 + d * 0.43)) + c * (d * 0.35 + 12) / steps + 3 * c + 22000 / n
        cost = update + 0.60 * reset * (full + c * (10 + d * 0.38) + 22000 / n)
        best = min(best, (cost, "guard", c))
    if p > 0.70 or (p > 0.50 and d < 640):
        return "mixed", 0
    return best[1:]


@dataclass
class Gate:
    """Route individual transitions using the size of the change and recent repairs."""

    miss: float = 0.0
    resets: int = 0

    def prefer_reset(self, n, m, d, h):
        overhead = min(0.18, 24000 / (n * m * _pair(d)))
        return h / m + min(0.65, self.miss) + overhead >= 0.93

    def observe(self, b, n):
        self.miss = 0.7 * (b / n) + 0.3 * self.miss


def outer(n, m, d, k, t):
    """Start with a dense reduction if the tail or the pilot would already be expensive."""
    batch = max(64, ceil(1.5 * t))
    full = n * m * _pair(d)
    if full < 710000 or batch / n + 24 * k / m >= 0.72:
        return "mixed"
    return "recycle" if m >= 640 and n >= 512 else "witness"
