"""Shared machinery of the two output-based scores, typicality and extremity.

Both turn the scaled value of every selected output column into a per-feature
value (:meth:`PercentileScore._per_feature`), place it on that column's own
reference distribution (a per-column percentile, higher = more of the score),
combine the percentiles across columns at the 66th percentile, and map that
aggregate through the reference's own distribution of it, so the reference
scores ~Uniform(0, 1) whatever the number of columns. The raw column is the
66th percentile of the per-feature values themselves. Subclasses define the
per-feature value, how a column's reference distribution is stored, and its
files.

The fit learns the per-column distributions only. Columns are combined at run
time: every fitted column by default, or the subset given as ``columns=``.
The reference's distribution of the aggregate, the calibration table, is then
built from the scaled reference kept in the shared state
(:meth:`SharedFitState.reference_levels`) for the columns combined, and kept
in memory for the next run on the same columns.
"""

from __future__ import annotations

import pathlib
import time
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from eosquality._columns import resolve_columns
from eosquality._files import write_json
from eosquality._layout import STATE_FILE
from eosquality.schema.infer import validate_against_schema
from eosquality.scores._base import ReferenceComponent, read_json
from eosquality.scores._calibration import (
    _QUANTILE_CHUNK,
    _cdf_score,
    _sorted_finite,
    q66,
)
from eosquality.scores._inputs import _make_query_repr, _reference_repr, _resolve_shared
from eosquality.shared.levels import dequantize
from eosquality.shared.state import SharedFitState
from eosquality.utils.logging import logger


def take_columns(table: np.ndarray, idx: list[int] | None) -> np.ndarray:
    """A per-column table ``(n_bins, n_features)`` restricted to some columns.

    Parameters
    ----------
    table : numpy.ndarray
        One column per fitted feature.
    idx : list of int or None
        Positions of the columns to keep; ``None`` keeps them all.

    Returns
    -------
    numpy.ndarray
    """
    return table if idx is None else table[:, idx]


@dataclass
class PercentileRunResult:
    """Result returned by ``Typicality.run`` and ``Extremity.run``."""

    score: pd.Series  # (n_query,) whole-model percentile, in (0, 1]
    score_raw: pd.Series  # (n_query,) Q66 of the per-feature values
    per_feature: pd.DataFrame  # (n_query, n_features) per-feature values
    per_feature_pct: pd.DataFrame  # (n_query, n_features) per-column percentiles
    metadata: dict[str, Any] = field(default_factory=dict)


class PercentileScore(ReferenceComponent):
    """Base of :class:`Typicality` and :class:`Extremity` (shared state only)."""

    #: Public score name, e.g. ``"ref_typicality"``; the Series are ``<SCORE>_pct``
    #: and ``<SCORE>_raw``.
    SCORE: ClassVar[str] = ""

    def __init__(self) -> None:
        super().__init__()
        # Calibration of the columns the last run combined (not saved): the
        # columns, the table (n_ref,) and its anchor.
        self._calibrated: tuple[tuple[str, ...], np.ndarray, float] | None = None

    # -- what a subclass provides -------------------------------------------

    def _per_feature(self, scaled: np.ndarray, idx=None) -> np.ndarray:
        """Per-feature values ``(n, n_features)`` of scaled values; NaN stays NaN.

        With ``idx`` (positions among the fitted columns), ``scaled`` holds
        those columns only.
        """
        raise NotImplementedError

    def _percentiles(
        self, scaled: np.ndarray, per_feature: np.ndarray, idx=None
    ) -> np.ndarray:
        """Per-column percentiles ``(n, n_features)``; NaN stays NaN (``idx`` as above)."""
        raise NotImplementedError

    def _fit_columns(self, scaled: np.ndarray, columns: list[str]) -> None:
        """Learn each column's reference distribution from the scaled reference."""
        raise NotImplementedError

    def _save_columns(self, folder: pathlib.Path) -> dict[str, Any]:
        """Write the column distributions; return extra ``state.json`` entries."""
        raise NotImplementedError

    def _load_columns(self, folder: pathlib.Path, state: dict[str, Any]) -> None:
        """Read the column distributions written by :meth:`_save_columns`."""
        raise NotImplementedError

    def _has_columns(self) -> bool:
        """Whether the column distributions are present."""
        raise NotImplementedError

    # -- fit / run ----------------------------------------------------------

    def fit(
        self,
        reference: pd.DataFrame,
        *,
        eos_id: str | None = None,
        version: str | None = None,
        shared: SharedFitState | None = None,
    ):
        """Learn the per-column reference distributions.

        Nothing is combined across columns here; see :meth:`run`.

        Parameters
        ----------
        reference : pandas.DataFrame
            Predictions on the reference library.
        eos_id, version : str, optional
            Model id and version, needed only to fit ``shared`` here.
        shared : SharedFitState, optional
            Pre-fit shared state (as passed by :class:`ErsiliaQuality`).

        Returns
        -------
        PercentileScore
            ``self``, fitted.
        """
        t0 = time.perf_counter()
        name = type(self).__name__
        shared = _resolve_shared(
            reference, shared=shared, eos_id=eos_id, version=version, component=name
        )
        scaled = _reference_repr(shared, reference)
        self._fit_columns(scaled, list(shared.selected_columns))
        self._calibrated = None
        self._shared = shared
        self._finish_fit(t0)
        logger.debug(f"{name} fit | duration={self._fit_duration_seconds:.3f}s")
        return self

    def _calibration(
        self, scaled: np.ndarray, idx: list[int] | None = None
    ) -> tuple[np.ndarray, float]:
        """Calibration table and anchor of the reference over some columns.

        Parameters
        ----------
        scaled : numpy.ndarray
            ``(n_ref, n_columns)`` scaled reference as int16 levels; with
            ``idx``, those columns only.
        idx : list of int, optional
            Positions of the columns among the fitted ones.

        Returns
        -------
        table : numpy.ndarray
            Ascending Q66 of the per-column percentiles of every reference
            molecule (finite values only).
        anchor : float
            Mean calibrated score of the reference against that table.
        """
        aggregate = np.empty(scaled.shape[0], dtype=np.float64)
        # Row blocks bound the float copies of a 1.35M-row reference.
        for start in range(0, scaled.shape[0], _QUANTILE_CHUNK):
            block = dequantize(scaled[start : start + _QUANTILE_CHUNK])
            percentiles = self._percentiles(block, self._per_feature(block, idx), idx)
            aggregate[start : start + _QUANTILE_CHUNK] = q66(percentiles)
        table = _sorted_finite(aggregate, type(self).__name__)
        return table, float(np.nanmean(_cdf_score(aggregate, table)))

    def _column_calibration(self, columns: list[str]) -> tuple[np.ndarray, float]:
        """Calibration table and anchor of some fitted columns (the last is kept)."""
        key = tuple(columns)
        if self._calibrated is None or self._calibrated[0] != key:
            position = {n: j for j, n in enumerate(self.shared_.selected_columns)}
            table, anchor = self._calibration(
                self.shared_.reference_levels(columns), [position[n] for n in columns]
            )
            logger.debug(
                f"{type(self).__name__} | calibrated on {len(columns)} of "
                f"{len(position)} columns | anchor={anchor:.4f}"
            )
            self._calibrated = (key, table, anchor)
        return self._calibrated[1], self._calibrated[2]

    def run(
        self,
        query: pd.DataFrame,
        *,
        query_repr: np.ndarray | None = None,
        columns: list[str] | None = None,
    ) -> PercentileRunResult:
        """Score query samples.

        Parameters
        ----------
        query : pandas.DataFrame
            The reference's numeric output columns.
        query_repr : numpy.ndarray, optional
            Pre-scaled, feature-selected query array; skips validation and scaling
            (the orchestrator shares this work across scores).
        columns : list of str, optional
            Fitted columns to combine; every fitted column by default. The
            percentile is then calibrated against the reference's own values
            over those columns.

        Returns
        -------
        PercentileRunResult
            Percentile, Q66 aggregate, per-feature values and metadata, for
            the combined columns.
        """
        self._check_fitted()
        if query_repr is None:
            validate_against_schema(query, self.shared_.schema)
            query_repr = _make_query_repr(self.shared_, query)
        fitted = list(self.shared_.selected_columns)
        names = resolve_columns(columns, fitted)
        per_feature = self._per_feature(query_repr)
        per_feature_pct = self._percentiles(query_repr, per_feature)
        if len(names) < len(fitted):
            keep = [fitted.index(n) for n in names]
            per_feature = per_feature[:, keep]
            per_feature_pct = per_feature_pct[:, keep]
        table, anchor = self._column_calibration(names)
        score = _cdf_score(q66(per_feature_pct), table)
        idx = list(query.index)
        return PercentileRunResult(
            score=pd.Series(score, index=idx, name=f"{self.SCORE}_pct"),
            score_raw=pd.Series(q66(per_feature), index=idx, name=f"{self.SCORE}_raw"),
            per_feature=pd.DataFrame(per_feature, index=idx, columns=names),
            per_feature_pct=pd.DataFrame(per_feature_pct, index=idx, columns=names),
            metadata={"anchor": anchor},
        )

    # -- persistence --------------------------------------------------------

    def _save_own(self, folder: pathlib.Path) -> None:
        state = {
            "columns": list(self.shared_.selected_columns),
            **self._save_columns(folder),
        }
        write_json(folder / STATE_FILE, state)

    def _load_own(self, folder: pathlib.Path) -> None:
        state = read_json(folder / STATE_FILE, self.NAME)
        self._check_columns(state["columns"], self.shared_.selected_columns, STATE_FILE)
        self._load_columns(folder, state)

    @property
    def is_fitted_(self) -> bool:
        """Whether the component is fitted (or loaded).

        Returns
        -------
        bool
        """
        return self._shared is not None and self._has_columns()

    @property
    def anchor_(self) -> float:
        """Mean calibrated score of the reference molecules (about 0.5).

        Over every fitted column. It is computed from the scaled reference
        when first asked for, as a run on every column would.

        Returns
        -------
        float
        """
        self._check_fitted()
        return self._column_calibration(list(self.shared_.selected_columns))[1]
