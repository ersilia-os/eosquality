"""The shared fit state as the scaled inputs of the output-based scores.

How typicality and extremity get their shared state (given, or fitted from the
reference) and turn reference or query predictions into the scaled matrix of
the selected columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eosquality.preprocess import PreprocessPipeline
from eosquality.schema.infer import validate_against_schema
from eosquality.shared.fit import fit_shared
from eosquality.shared.levels import snap
from eosquality.shared.state import SharedFitState


def _make_pipeline(shared: SharedFitState) -> PreprocessPipeline:
    """Rebuild a fitted :class:`PreprocessPipeline` from the shared state."""
    return PreprocessPipeline.from_state(
        {
            "schema": shared.schema,
            "scaler_params": shared.scaler_params,
        }
    )


def _make_query_repr(shared: SharedFitState, df: pd.DataFrame) -> np.ndarray:
    """Scale ``df`` via the shared pipeline and project to the selected features.

    Every score that needs a per-row representation in output space should
    use this helper instead of calling the pipeline directly, so feature
    selection is applied consistently at fit time and run time.

    The values are moved to the 16-bit grid of :mod:`eosquality.shared.levels`,
    as the reference's are at fit: a query equal to a reference molecule then
    has exactly its values, hence its rank, also in a column with few
    distinct values, where the smallest difference would put it beside the
    reference molecules it is tied with.
    """
    return snap(shared.filter_features(_make_pipeline(shared).transform(df)))


def _reference_repr(shared: SharedFitState, reference: pd.DataFrame) -> np.ndarray:
    """Scaled + feature-selected reference matrix for fit-time use.

    Reuses ``shared.ref_repr`` (computed once by :func:`fit_shared`) when it
    is row-aligned with ``reference``; otherwise re-applies the pipeline.
    Avoids re-running the eosframes transform over the full reference in
    every score's ``fit``. Either way the values are on the 16-bit grid of
    :mod:`eosquality.shared.levels`, as the saved reference is.
    """
    ref_repr = shared.ref_repr
    if (
        ref_repr is not None
        and shared.reference_ids is not None
        and reference.index.equals(shared.reference_ids)
    ):
        return ref_repr
    return _make_query_repr(shared, reference)


def _resolve_shared(
    reference: pd.DataFrame,
    *,
    shared: SharedFitState | None,
    eos_id: str | None,
    version: str | None,
    component: str,
) -> SharedFitState:
    """Return ``shared`` (validated against ``reference``) or fit it here."""
    if shared is not None:
        validate_against_schema(reference, shared.schema)
        return shared
    if eos_id is None or version is None:
        raise ValueError(
            f"{component}.fit needs either a pre-fit shared= argument, or "
            "eos_id= and version= so it can fit the shared state itself."
        )
    return fit_shared(reference, eos_id=eos_id, version=version)
