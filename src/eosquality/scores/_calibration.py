"""Calibration maths shared by the scores: row quantiles and the mid-rank CDF.

Pure numpy. :func:`_cdf_score` is the single CDF implementation of the
package, and :func:`q66` the single way to combine per-column values into one
value per molecule.
"""

from __future__ import annotations

import numpy as np

# Quantile that collapses per-column values into one value per molecule, for
# every score (see :func:`q66`). Using Q66 (rather than the mean / Q50) shifts
# the aggregate toward the upper end of the per-column distribution, so the
# subsequent CDF calibration has more dynamic range at the "typical" /
# "extreme" tail.
AGGREGATE_QUANTILE = 0.66


# Rows per block in _row_nanquantile.
_QUANTILE_CHUNK = 262_144


def _row_nanquantile(values: np.ndarray, q: float) -> np.ndarray:
    """Row-wise ``np.nanquantile(values, q, axis=1)`` (linear method), vectorised.

    numpy's ``nanquantile`` along an axis falls back to a Python loop over
    rows, about 100 s for the 1.35M-row reference library. Sorting each row
    (NaN last) and interpolating at ``q * (n_finite - 1)`` gives identical
    values in well under a second. All-NaN rows (and zero columns) give NaN.
    It differs from numpy only for infinite values, which numpy turns into
    NaN when interpolating; no caller produces them.

    Parameters
    ----------
    values : numpy.ndarray
        ``(n_rows, n_columns)`` array; NaN entries are ignored.
    q : float
        Quantile in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        ``(n_rows,)`` float64.
    """
    values = np.asarray(values)
    n_rows = values.shape[0]
    if values.ndim != 2 or values.shape[1] == 0:
        return np.full(n_rows, np.nan)
    # Row blocks bound the temporary copies (sorted values, NaN mask) to a few
    # hundred MB, whatever the number of rows.
    out = np.empty(n_rows, dtype=np.float64)
    for start in range(0, n_rows, _QUANTILE_CHUNK):
        stop = min(start + _QUANTILE_CHUNK, n_rows)
        out[start:stop] = _row_nanquantile_block(values[start:stop], q)
    return out


def _row_nanquantile_block(values: np.ndarray, q: float) -> np.ndarray:
    """:func:`_row_nanquantile` for one block of rows."""
    values = values.astype(np.float64, copy=False)
    n_rows = values.shape[0]
    ordered = np.sort(values, axis=1)  # NaN sorts last
    n_finite = np.count_nonzero(~np.isnan(values), axis=1)
    has_values = n_finite > 0
    position = q * np.maximum(n_finite - 1, 0)
    lower = np.floor(position).astype(np.int64)
    upper = np.minimum(lower + 1, np.maximum(n_finite - 1, 0))
    fraction = position - lower
    rows = np.arange(n_rows)
    a = ordered[rows, lower]
    b = ordered[rows, upper]
    # numpy's _lerp: interpolate from whichever end is closer, for exactness.
    diff = b - a
    out = np.where(fraction >= 0.5, b - diff * (1.0 - fraction), a + diff * fraction)
    out = np.where(fraction == 0, a, out)
    return np.where(has_values, out, np.nan)


_SORT_NEEDLES_MIN = 50_000  # above this, sorted lookups beat random ones


def _search_both(sorted_self: np.ndarray, values: np.ndarray):
    """``searchsorted`` of ``values`` on both sides (NaN last, as numpy sorts it).

    Large inputs are looked up in sorted order, which is much more cache
    friendly; the result is the same.
    """
    if values.size < _SORT_NEEDLES_MIN:
        return (
            np.searchsorted(sorted_self, values, side="left"),
            np.searchsorted(sorted_self, values, side="right"),
        )
    shape, values = values.shape, values.ravel()
    order = np.argsort(values)
    needles = values[order]
    below = np.empty(values.size, dtype=np.intp)
    at_or_below = np.empty(values.size, dtype=np.intp)
    below[order] = np.searchsorted(sorted_self, needles, side="left")
    at_or_below[order] = np.searchsorted(sorted_self, needles, side="right")
    return below.reshape(shape), at_or_below.reshape(shape)


def _cdf_score(values: np.ndarray, sorted_self: np.ndarray) -> np.ndarray:
    """Map per-row values to calibrated scores via the reference CDF.

    Single source of truth for every CDF-calibrated score in the package.
    ``sorted_self`` is the ascending array of the same raw quantity computed
    on the reference (finite values only); a value above the reference
    median maps above 0.5, so the score reads "higher = more of the raw
    quantity".

    The CDF uses **mid-ranks**, ``cdf = (#{ref < v} + #{ref ≤ v}) / (2n)``,
    so a value tied with many reference rows sits in the middle of its tie
    block instead of at its top. Reference rows scored against their own
    CDF therefore average exactly 0.5 even for heavily tied raw values
    (e.g. a one-output model, or quantised typicality). Results are
    clipped to ``[eps, 1]`` with ``eps = 1 / (2n)``; NaN values stay NaN.
    """
    n = sorted_self.size
    if n == 0:
        raise ValueError("Cannot calibrate against an empty reference distribution.")
    values = np.asarray(values, dtype=np.float64)
    below, at_or_below = _search_both(sorted_self, values)
    cdf = (below + at_or_below) / (2.0 * n)
    out = np.clip(cdf, 1.0 / (2.0 * n), 1.0)
    return np.where(np.isnan(values), np.nan, out)


def _sorted_finite(values: np.ndarray, component: str) -> np.ndarray:
    """Ascending float64 copy of the finite entries of ``values`` (the CDF table)."""
    finite = np.sort(values[np.isfinite(values)]).astype(np.float64)
    if finite.size == 0:
        raise ValueError(
            f"{component}.fit: no reference row has a finite raw value, so no "
            "CDF calibration is possible. Check the reference data."
        )
    return finite


def q66(values: np.ndarray) -> np.ndarray:
    """Per-row Q66 across columns, ignoring NaN; an all-NaN row gives NaN.

    The one rule that combines per-column values (typicality and extremity
    features, per-column training distances) into a single value per molecule.

    Parameters
    ----------
    values : numpy.ndarray
        ``(n, n_columns)`` values.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` float.
    """
    return _row_nanquantile(values, AGGREGATE_QUANTILE)


def percentile_tables(counts: np.ndarray) -> np.ndarray:
    """Mid-rank percentile of each bin of per-column reference counts.

    The share of reference values in a lower bin plus half the share in the
    same bin, as in :func:`_cdf_score`: values in the highest bins score near
    1. Typicality bins the reference's densities, extremity its levels. A
    column with no counted value gives NaN.

    Parameters
    ----------
    counts : numpy.ndarray
        ``(n_bins, n_features)`` reference counts per bin, bins ascending.

    Returns
    -------
    numpy.ndarray
        ``(n_bins, n_features)`` percentiles in ``(0, 1]``.
    """
    counts = np.asarray(counts, dtype=np.float64)
    n = counts.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mid = (np.cumsum(counts, axis=0) - 0.5 * counts) / n
        return np.where(n > 0, np.clip(mid, 0.5 / n, 1.0), np.nan)
