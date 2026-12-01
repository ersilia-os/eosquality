"""Build a SharedFitState from a raw reference DataFrame."""

from __future__ import annotations

import time

import pandas as pd

from eosquality._registry import DEFAULT_MAX_FEATURES
from eosquality.preprocess import PreprocessPipeline
from eosquality.schema.infer import infer_schema
from eosquality.shared.feature_selection import select_features_by_correlation
from eosquality.shared.levels import dequantize, quantize
from eosquality.shared.metadata import compute_metadata
from eosquality.shared.state import SharedFitState
from eosquality.utils.logging import logger


def fit_shared(
    reference: pd.DataFrame,
    eos_id: str,
    version: str,
    *,
    library_id: str = "",
    library_path: str = "",
    max_features: int | None = DEFAULT_MAX_FEATURES,
) -> SharedFitState:
    """Compute the shared fit state from a raw reference DataFrame.

    Parameters
    ----------
    reference : pandas.DataFrame
        Predictions on the reference library.
    eos_id, version : str
        Model identifier and version.
    library_id : str, optional
        Identity of the reference library the reference is aligned with.
    library_path : str, optional
        Absolute path of a non-canonical library folder (``""`` for the
        canonical one).
    max_features : int, optional
        Cap on columns kept by correlation-cluster medoid selection; ``None``
        disables it.

    Returns
    -------
    SharedFitState
        Schema, scaler, metadata, selected columns, ``ref_levels`` (the
        scaled reference of the selected columns on its 16-bit grid) and
        ``ref_repr`` (the same values as floats).
    """
    t0 = time.perf_counter()
    schema = infer_schema(reference)
    metadata = compute_metadata(reference, eos_id=eos_id, version=version)
    metadata.library_id = library_id
    metadata.library_path = library_path
    logger.debug(
        f"shared | reference {len(reference):,} rows · {len(schema.columns)} "
        f"columns: {', '.join(schema.column_names[:8])}"
        + ("…" if len(schema.columns) > 8 else "")
    )
    pipeline = PreprocessPipeline(schema=schema)
    ref_repr_full = pipeline.fit_transform(reference)
    pipeline_state = pipeline.get_state()
    selected_columns = select_features_by_correlation(
        ref_repr_full, schema.column_names, max_features
    )
    name_to_idx = {n: i for i, n in enumerate(schema.column_names)}
    ref_repr = (
        ref_repr_full[:, [name_to_idx[c] for c in selected_columns]]
        if len(selected_columns) < len(schema.column_names)
        else ref_repr_full
    )
    # Snapped once, here: the scores are fitted on the values that are saved,
    # so a table rebuilt from the saved matrix is the one a fit would build.
    ref_levels = quantize(ref_repr)
    ref_repr = dequantize(ref_levels)
    metadata.fit_duration_seconds = float(time.perf_counter() - t0)
    logger.info(
        f"fit_shared | {len(reference):,} rows × {len(schema.columns)} columns → "
        f"{len(selected_columns)} selected | {metadata.fit_duration_seconds:.1f}s"
    )
    return SharedFitState(
        schema=schema,
        scaler_params=pipeline_state["scaler_params"],
        metadata=metadata,
        reference_ids=reference.index,
        ref_repr=ref_repr,
        ref_levels=ref_levels,
        selected_columns=selected_columns,
    )
