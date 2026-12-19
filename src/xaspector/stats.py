"""The paper's comparison of two models: the relative difference of their mean test errors, with 95% intervals from
resampling test materials.

D(X, Y) = mean error of X / mean error of Y - 1, negative when X is better. Each of 10,000 resamples draws as many test
materials as there are, with replacement (seed 20261201), and recomputes both means over the sites of the drawn
materials, each counted as often as it was drawn; the interval is the 2.5th and 97.5th percentiles. A difference is meaningful when its estimate passes the
threshold set in advance (a factor of 0.9 either way: -10% or +11.1%) and its interval excludes zero, and the two are
equivalent when the whole interval lies within it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import BOOTSTRAP_SEED, MARGIN_HIGH, MARGIN_LOW, RESAMPLES


class Resampler:
    """Fixed resamples of the test materials, shared by every comparison on the same test set."""

    def __init__(self, materials, resamples: int = RESAMPLES, seed: int = BOOTSTRAP_SEED):
        self.materials = np.unique(np.asarray(materials).astype(str))
        n = len(self.materials)
        draws = np.random.default_rng(seed).integers(0, n, size=(resamples, n))
        self.weights = np.stack([np.bincount(row, minlength=n) for row in draws]).astype(np.float64)

    def pooled(self, error, materials, mask=None):
        """Mean error over the selected sites and its resampled values; error and materials are per site."""
        error, materials = np.asarray(error, np.float64), np.asarray(materials).astype(str)
        keep = np.ones(len(error), bool) if mask is None else np.asarray(mask, bool)
        if not np.isfinite(error[keep]).all():
            raise ValueError("Non-finite site errors: every model must be scored on the same sites")
        index = np.searchsorted(self.materials, materials[keep])
        if not np.array_equal(self.materials[np.clip(index, 0, len(self.materials) - 1)], materials[keep]):
            raise ValueError("A site's material is not among the resampled test materials")
        s = np.bincount(index, weights=error[keep], minlength=len(self.materials))
        c = np.bincount(index, minlength=len(self.materials)).astype(np.float64)
        num, den = self.weights @ s, self.weights @ c
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = np.where(den > 0, num / den, np.nan)
        return s.sum() / c.sum(), boot

    def compare(self, error_x, error_y, materials, mask=None) -> "Contrast":
        (px, bx), (py, by) = self.pooled(error_x, materials, mask), self.pooled(error_y, materials, mask)
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = np.where(by > 0, bx / by - 1, np.nan)
        ok = boot[np.isfinite(boot)]
        low, high = np.percentile(ok, [2.5, 97.5])
        return Contrast(float(px / py - 1), float(low), float(high))


@dataclass(frozen=True)
class Contrast:
    point: float
    low: float
    high: float

    @property
    def percent(self):
        return 100 * self.point, 100 * self.low, 100 * self.high

    @property
    def reading(self) -> str:
        if self.point <= MARGIN_LOW and self.high < 0:
            return "first meaningfully better"
        if self.point >= MARGIN_HIGH and self.low > 0:
            return "second meaningfully better"
        if self.low >= MARGIN_LOW and self.high <= MARGIN_HIGH:
            return "equivalent"
        if self.low > 0 or self.high < 0:
            return "resolved, below threshold"
        return "unresolved"

    def __str__(self):
        p, lo, hi = self.percent
        return f"{p:+.1f}% [{lo:+.1f}, {hi:+.1f}]"
