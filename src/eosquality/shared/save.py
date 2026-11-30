"""Serialize a SharedFitState into <root>/shared/."""

from __future__ import annotations

import dataclasses
import pathlib

from eosquality import _layout as layout
from eosquality._files import write_json
from eosquality.shared.state import SharedFitState
from eosquality.utils.logging import logger

SUBFOLDER = layout.SHARED_DIR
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
    folder = pathlib.Path(root) / SUBFOLDER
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

    logger.debug(
        f"  shared/ | {len(state.schema.columns)} columns"
        f" | selected {len(state.selected_columns)}"
    )
    return folder
