"""Read a SharedFitState from <root>/shared/."""

from __future__ import annotations

import pathlib
from dataclasses import fields

from eosquality import _layout as layout
from eosquality._files import read_json
from eosquality.exceptions import ArtifactVersionError
from eosquality.schema.models import ColumnSpec, Schema
from eosquality.shared.metadata import (
    ARTIFACT_FORMAT_VERSION,
    FitMetadata,
)
from eosquality.shared.state import SharedFitState
from eosquality.utils.logging import logger

SUBFOLDER = layout.SHARED_DIR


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
    folder = pathlib.Path(root) / SUBFOLDER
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
    )


def _metadata_from_dict(d: dict) -> FitMetadata:
    """Reconstruct a :class:`FitMetadata` from its JSON payload (unknown keys are ignored)."""
    known = {f.name for f in fields(FitMetadata)}
    # Artifacts written before format versioning have no field: format 1. The
    # fit time is not in this file (see manifest.json); the columns are read
    # from schema.json.
    defaults = {"format_version": 1, "fit_timestamp": "", "columns": []}
    return FitMetadata(**{**defaults, **{k: v for k, v in d.items() if k in known}})
