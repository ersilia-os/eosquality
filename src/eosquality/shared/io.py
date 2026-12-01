"""Save and load a :class:`SharedFitState` under ``<root>/shared/``.

The two directions live together because they define one format: what
:func:`save_shared` leaves out, :func:`load_shared` must rebuild.
"""

from __future__ import annotations

import dataclasses
import pathlib
from dataclasses import fields

from eosquality import _layout as layout
from eosquality._files import read_json, save_arrays, write_json
from eosquality.exceptions import ArtifactVersionError, IncompatibleArtifactsError
from eosquality.schema.models import ColumnSpec, Schema
from eosquality.shared.metadata import ARTIFACT_FORMAT_VERSION, FitMetadata
from eosquality.shared.state import SharedFitState
from eosquality.utils.logging import logger

# Kept in memory and in the manifest only, so that the same fit gives the
# same files; `columns` repeats schema.json.
_NOT_SAVED = ("fit_timestamp", "fit_duration_seconds", "columns")


def save_shared(state: SharedFitState, root: str | pathlib.Path) -> pathlib.Path:
    """Write the SharedFitState into ``<root>/shared/``.

    Files written:

    - ``schema.json`` — :class:`Schema` column specs.
    - ``scaler.json`` — eosframes scaler params.
    - ``metadata.json`` — :class:`FitMetadata` (provenance + stats), without
      the fit time: that is in the top-level ``manifest.json``.
    - ``selected_columns.json`` — names of the columns kept after the
      fit-time correlation-cluster reduction. Equals the full schema when
      no reduction was applied.
    - ``reference_scaled.npz`` — the scaled reference of each selected column
      as int16 levels (:mod:`eosquality.shared.levels`), which a run reads
      to combine the columns. Left out when the state has none.

    Parameters
    ----------
    state : SharedFitState
        The shared state.
    root : str or pathlib.Path
        Folder to write ``shared/`` into.

    Returns
    -------
    pathlib.Path
        The ``shared`` folder.
    """
    folder = pathlib.Path(root) / layout.SHARED_DIR
    folder.mkdir(parents=True, exist_ok=True)

    metadata = dataclasses.asdict(state.metadata)
    for key in _NOT_SAVED:
        del metadata[key]
    write_json(folder / layout.SCHEMA_FILE, dataclasses.asdict(state.schema))
    write_json(folder / layout.SCALER_FILE, state.scaler_params)
    write_json(folder / layout.METADATA_FILE, metadata)
    write_json(
        folder / layout.SELECTED_COLUMNS_FILE,
        {"selected_columns": list(state.selected_columns)},
    )

    try:
        levels = state.reference_levels(list(state.selected_columns))
    except IncompatibleArtifactsError:
        levels = None
    if levels is not None:
        save_arrays(
            folder / layout.REFERENCE_SCALED_FILE,
            {layout.set_key(j): levels[:, j] for j in range(levels.shape[1])},
        )

    logger.debug(
        f"  shared/ | {len(state.schema.columns)} columns"
        f" | selected {len(state.selected_columns)}"
    )
    return folder


def load_shared(root: str | pathlib.Path) -> SharedFitState:
    """Read the SharedFitState from ``<root>/shared/``.

    Parameters
    ----------
    root : str or pathlib.Path
        Folder that contains ``shared/``.

    Returns
    -------
    SharedFitState
    """
    folder = pathlib.Path(root) / layout.SHARED_DIR
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Expected shared fit state at {folder}, but the folder does not exist."
        )

    metadata = _metadata_from_dict(read_json(folder / layout.METADATA_FILE))
    if metadata.format_version != ARTIFACT_FORMAT_VERSION:
        raise ArtifactVersionError(
            f"Artifacts at {root} use format version {metadata.format_version}; "
            f"this eosquality install reads format {ARTIFACT_FORMAT_VERSION}. "
            "Refit with the current version."
        )
    schema = Schema(
        columns=[
            ColumnSpec(**c) for c in read_json(folder / layout.SCHEMA_FILE)["columns"]
        ]
    )
    metadata.columns = [c.name for c in schema.columns]
    scaler_params = read_json(folder / layout.SCALER_FILE)
    selected_columns = list(
        read_json(folder / layout.SELECTED_COLUMNS_FILE)["selected_columns"]
    )

    logger.debug(
        f"  shared/ | {len(schema.columns)} columns | selected {len(selected_columns)}"
    )
    return SharedFitState(
        schema=schema,
        scaler_params=scaler_params,
        metadata=metadata,
        selected_columns=selected_columns,
        levels_file=folder / layout.REFERENCE_SCALED_FILE,
    )


def _metadata_from_dict(d: dict) -> FitMetadata:
    """Reconstruct a :class:`FitMetadata` from its JSON payload (unknown keys are ignored)."""
    known = {f.name for f in fields(FitMetadata)}
    # Artifacts written before format versioning have no field: format 1. The
    # fit time is not in this file (see manifest.json); the columns are read
    # from schema.json.
    defaults = {"format_version": 1, "fit_timestamp": "", "columns": []}
    return FitMetadata(**{**defaults, **{k: v for k, v in d.items() if k in known}})
