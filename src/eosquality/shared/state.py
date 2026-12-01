"""SharedFitState: the fit artifact every score depends on."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from eosquality import _layout as layout
from eosquality.exceptions import IncompatibleArtifactsError
from eosquality.schema.models import Schema
from eosquality.shared.metadata import FitMetadata


@dataclass
class SharedFitState:
    """Schema + eosframes scaler + metadata + selected feature subset.

    Computed once per fit pass (by :func:`fit_shared`) and consumed by every
    score component. Persisted under ``<root>/shared/``.

    The ``selected_columns`` field carries the post-reduction subset of
    feature column names. It is always a subset (or full copy) of
    ``schema.column_names``, preserving original order. When no reduction
    is applied it equals the full column list, so downstream consumers can
    treat it uniformly via :meth:`filter_features`.

    The ``ref_repr`` field carries the eosframes-scaled reference matrix
    projected onto ``selected_columns`` — shape ``(n_ref, n_selected)``.
    Set by :func:`fit_shared` after the scaler runs; score fits reuse it
    instead of re-scaling the reference. Neither it nor ``reference_ids`` (the
    reference's row index, which tells whether ``ref_repr`` belongs to a given
    reference) is saved: no score reads them at run time, and
    :class:`~eosquality.quality.ErsiliaQuality` drops both once its scores are
    fitted (a later standalone score fit then re-scales the reference).

    ``ref_levels`` is the same matrix on its 16-bit grid (see
    :mod:`eosquality.shared.levels`), int16, ``(n_ref, n_selected)``. It is
    kept after the fit and saved: typicality and extremity combine the output
    columns at run time, and calibrating that needs the reference's
    row-aligned values. A loaded state has ``levels_file`` instead and reads
    the columns it is asked for (:meth:`reference_levels`).
    """

    schema: Schema
    scaler_params: dict[str, Any]
    metadata: FitMetadata
    selected_columns: list[str] = field(default_factory=list)
    reference_ids: pd.Index | None = None
    ref_repr: np.ndarray | None = None
    ref_levels: np.ndarray | None = None
    levels_file: pathlib.Path | None = None

    def reference_levels(self, columns: list[str]) -> np.ndarray:
        """The scaled reference of some selected columns, as int16 levels.

        Parameters
        ----------
        columns : list of str
            Selected columns, in any order.

        Returns
        -------
        numpy.ndarray
            ``(n_ref, len(columns))`` int16; see
            :func:`eosquality.shared.levels.dequantize`.

        Raises
        ------
        IncompatibleArtifactsError
            If the state has no scaled reference (it was not fitted or loaded
            with one).
        """
        position = {name: j for j, name in enumerate(self.selected_columns)}
        idx = [position[name] for name in columns]
        if self.ref_levels is not None:
            return self.ref_levels[:, idx]
        if self.levels_file is None or not self.levels_file.is_file():
            raise IncompatibleArtifactsError(
                "The shared state has no scaled reference "
                f"({layout.REFERENCE_SCALED_FILE}), which typicality and extremity "
                "need to combine the output columns. Refit the model."
            )
        with np.load(self.levels_file) as npz:
            return np.stack([npz[layout.set_key(j)] for j in idx], axis=1)

    def selected_indices(self) -> np.ndarray:
        """Map ``selected_columns`` back to positional indices in ``schema``.

        Returns
        -------
        numpy.ndarray
        """
        name_to_idx = {n: i for i, n in enumerate(self.schema.column_names)}
        return np.asarray(
            [name_to_idx[c] for c in self.selected_columns], dtype=np.int64
        )

    def filter_features(self, arr: np.ndarray) -> np.ndarray:
        """Project ``arr`` (``..., n_full_features``) onto the selected columns.

        Returns ``arr`` unchanged when no reduction was applied (the
        selected set equals the full schema). Otherwise slices the trailing
        axis to the selected indices.

        Parameters
        ----------
        arr : numpy.ndarray
            Array whose last axis has one entry per schema column.

        Returns
        -------
        numpy.ndarray
        """
        if len(self.selected_columns) == len(self.schema.column_names):
            return arr
        return arr[..., self.selected_indices()]
