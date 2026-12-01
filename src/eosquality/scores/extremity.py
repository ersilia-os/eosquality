"""Extremity score: how far each scaled value sits from the per-column center.

Extremity is position-based: per-feature extremity is the absolute value
of the eosframes-scaled value, clipped at 1.0. The most central value
(scaled to 0) scores 0; values at the rails (scaled to ±1 or beyond)
score 1. The sign is deliberately dropped: the score measures distance
from the centre, not direction. Complementary to typicality (which is
density-based, not position-based) — the pair (extremity, typicality)
describes a query better than either alone.

Missing values carry no information: a NaN feature stays NaN per feature
and is ignored by every aggregate; a row whose every feature is NaN scores
NaN (same policy as typicality).

Two columns are published for the whole model:

- ``ref_extremity_raw``: the **66th percentile** across features of the
  per-feature values (``AGGREGATE_QUANTILE``), in [0, 1].
- ``ref_extremity_pct``: each feature's value is first placed on that
  column's own reference distribution (mid-rank percentile among the
  reference's values, counted on the 32768 levels of the 16-bit grid of
  :mod:`eosquality.shared.levels`, so columns with different shapes weigh
  equally), the per-feature percentiles are
  aggregated at the same 66th percentile, and that aggregate is mapped
  through the reference's own sorted distribution of it. The result is
  uniform under the reference and comparable across models with different
  feature counts. The per-feature raw values and percentiles are returned
  as ``per_feature`` and ``per_feature_pct``.
"""

from __future__ import annotations

import pathlib
from typing import Any

import numpy as np

from eosquality._files import save_array
from eosquality._layout import LEVEL_COUNTS_FILE
from eosquality.scores._base import require_file
from eosquality.scores._calibration import percentile_tables
from eosquality.scores._percentile_score import PercentileScore, take_columns
from eosquality.shared.levels import MAX_LEVEL

SUBFOLDER = "extremity"


class Extremity(PercentileScore):
    """Position-based per-feature extremity scorer.

    Fitted state, beside the whole-model CDF table of
    :class:`~eosquality.scores._percentile_score.PercentileScore`:

    - ``level_counts``, ``(32768, n_features)``: how many reference values of
      each column sit at each level of ``min(|scaled|, 1)`` (saved);
    - ``pct_tables_``, ``(32768, n_features)``: the percentile of each level,
      derived from the counts (not saved).

    Depends only on :class:`SharedFitState`: no reference library required.
    """

    NAME = SUBFOLDER
    SCORE = "ref_extremity"

    def __init__(self) -> None:
        super().__init__()
        self._level_counts: np.ndarray | None = None  # (32768, n_features)
        self._pct_tables: np.ndarray | None = None  # (32768, n_features), derived

    def _per_feature(self, scaled: np.ndarray, idx=None) -> np.ndarray:
        return per_feature_extremity(scaled)

    def _percentiles(
        self, scaled: np.ndarray, per_feature: np.ndarray, idx=None
    ) -> np.ndarray:
        assert self._pct_tables is not None
        return lookup_level_percentiles(
            per_feature, take_columns(self._pct_tables, idx)
        )

    def _fit_columns(self, scaled: np.ndarray, columns: list[str]) -> None:
        self._level_counts = level_counts(per_feature_extremity(scaled))
        self._pct_tables = percentile_tables(self._level_counts)

    def _save_columns(self, folder: pathlib.Path) -> dict[str, Any]:
        assert self._level_counts is not None
        save_array(folder / LEVEL_COUNTS_FILE, self._level_counts)
        return {}

    def _load_columns(self, folder: pathlib.Path, state: dict[str, Any]) -> None:
        self._level_counts = np.load(
            require_file(folder / LEVEL_COUNTS_FILE, self.NAME)
        )
        self._pct_tables = percentile_tables(self._level_counts)

    def _has_columns(self) -> bool:
        return self._level_counts is not None and self._pct_tables is not None

    @property
    def pct_tables_(self) -> np.ndarray:
        """Per-column percentile of each extremity level (derived from the counts).

        Returns
        -------
        numpy.ndarray
            ``(32768, n_features)``.
        """
        self._check_fitted()
        assert self._pct_tables is not None
        return self._pct_tables


# ---------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------


def per_feature_extremity(scaled: np.ndarray) -> np.ndarray:
    """``min(|scaled|, 1)`` of eosframes-scaled values; NaN stays NaN.

    0 at a column's centre, 1 at (or beyond) the rails.

    Parameters
    ----------
    scaled : numpy.ndarray
        ``(n, n_features)`` output of :meth:`PreprocessPipeline.transform`.

    Returns
    -------
    numpy.ndarray
        ``(n, n_features)`` in ``[0, 1]``.
    """
    return np.minimum(np.abs(scaled), 1.0)


def _levels(per_feature: np.ndarray) -> np.ndarray:
    """Level (0 to 32767) of per-feature extremity values; NaN counts as 0."""
    return np.round(np.nan_to_num(per_feature) * MAX_LEVEL).astype(np.int64)


def level_counts(per_feature: np.ndarray) -> np.ndarray:
    """Reference counts of each extremity level, per column.

    Parameters
    ----------
    per_feature : numpy.ndarray
        ``(n_ref, n_features)`` per-feature extremity of the reference.

    Returns
    -------
    numpy.ndarray
        ``(32768, n_features)`` int32; NaN values are not counted.
    """
    n_features = per_feature.shape[1]
    counts = np.zeros((MAX_LEVEL + 1, n_features), dtype=np.int32)
    for j in range(n_features):
        column = per_feature[:, j]
        counts[:, j] = np.bincount(
            _levels(column[np.isfinite(column)]), minlength=MAX_LEVEL + 1
        )
    return counts


def lookup_level_percentiles(
    per_feature: np.ndarray, pct_tables: np.ndarray
) -> np.ndarray:
    """Mid-rank percentile of each per-feature value on its own column's levels.

    A value is looked up at its nearest level, so a reference value finds
    exactly its own rank. A column without reference values, and NaN values,
    give NaN.

    Parameters
    ----------
    per_feature : numpy.ndarray
        ``(n, n_features)`` per-feature extremity.
    pct_tables : numpy.ndarray
        ``(32768, n_features)`` from
        :func:`~eosquality.scores._calibration.percentile_tables`.

    Returns
    -------
    numpy.ndarray
        ``(n, n_features)`` percentiles in ``(0, 1]``.
    """
    if per_feature.shape[1] == 0:
        return np.ones((per_feature.shape[0], 0))
    out = pct_tables[_levels(per_feature), np.arange(per_feature.shape[1])[None, :]]
    out[np.isnan(per_feature)] = np.nan
    return out
