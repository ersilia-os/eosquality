"""TrainingFitState: per-column training sets + a Morgan index per distinct set.

Layout under ``<root>/training_sets/`` (``<root>`` is ``training_mode/`` in
an :class:`~eosquality.quality.ErsiliaQuality` artifacts folder)::

    metadata.json        # training_format_version, column order
    columns.json         # per column: its index folder and its molecule list
    ids.json             # per column: the id of each indexed molecule
    molecules.json       # every training molecule, one list per distinct list
    indices/c000/ …      # one VectorIndex folder per distinct molecule set
                         # (vector_index.h5, index.json)

The self-kNN distances of an index serve the fit only and are never written.

A column's index holds one molecule per distinct Morgan fingerprint
(``TrainingColumn.smiles``); ``all_smiles`` keeps the rest.

Columns measured on the same molecules (one screening panel) share an index.
Each index is built with :meth:`VectorIndex.build`, whose
identity-stripped self-kNN gives every training molecule its leave-one-out
nearest-training similarity — the calibration table for training scores.
"""

from __future__ import annotations

import pathlib
import shutil
import tempfile
import time
from dataclasses import dataclass, field

from eosquality import _layout as layout
from eosquality._files import read_json, write_json
from eosquality.exceptions import ArtifactVersionError
from eosquality.training.data import TrainingColumn
from eosquality.utils import console
from eosquality.utils.logging import logger
from eosquality.vectorindex import VectorIndex

SUBFOLDER = layout.TRAINING_SETS_DIR
# Bump when the meaning or layout of training_sets/ changes. Independent of
# ARTIFACT_FORMAT_VERSION so reference-only artifacts are unaffected. History:
# git log.
TRAINING_FORMAT_VERSION = 18
# Neighbours precomputed per training molecule (capped by column size).
TRAINING_MAX_K = 10


@dataclass
class TrainingFitState:
    """Training sets (one per output column) and their fingerprint indices."""

    columns: dict[str, TrainingColumn]
    indices: dict[str, VectorIndex]
    eos_id: str = ""
    version: str = ""
    # Keeps a fit-time build directory alive until the state is saved/dropped.
    _workdir: tempfile.TemporaryDirectory | None = field(default=None, repr=False)

    @property
    def set_keys(self) -> dict[str, str]:
        """The distinct training set of each column, as ``"c000"``, ``"c001"``, …

        Columns measured on the same molecules (one screening panel) have the
        same key: they share an index, a physchem domain and a calibration
        table. Keys are numbered in column order. Every training score and
        the saved layout group columns through this one mapping.

        Returns
        -------
        dict of str to str
            Column name → set key.
        """
        keys: dict[str, str] = {}  # molecule-set signature → key
        return {
            name: keys.setdefault(column.signature, layout.set_key(len(keys)))
            for name, column in self.columns.items()
        }

    @property
    def molecule_keys(self) -> dict[str, str]:
        """The distinct molecule list of each column, as ``"m000"``, ``"m001"``, …

        Columns can share an index (:attr:`set_keys`) and still differ in
        their molecules, when the difference is between stereoisomers; this
        groups them by every molecule. The saved molecule lists and
        ``trn_match`` use this one mapping.

        Returns
        -------
        dict of str to str
            Column name → molecule-list key.
        """
        keys: dict[tuple[str, ...], str] = {}
        return {
            name: keys.setdefault(tuple(column.all_smiles), f"m{len(keys):03d}")
            for name, column in self.columns.items()
        }

    @property
    def column_names(self) -> list[str]:
        """Output columns with a training set, in order.

        Returns
        -------
        list of str
        """
        return list(self.columns)


def fit_training(
    columns: dict[str, TrainingColumn], *, eos_id: str, version: str
) -> TrainingFitState:
    """Build a Morgan :class:`VectorIndex` per distinct training set (in a temp dir).

    Columns measured on the same molecules (one screening panel) share one
    index.

    Parameters
    ----------
    columns : dict of str to TrainingColumn
        Loaded training sets.
    eos_id, version : str
        Model id and version, stored with the training state.

    Returns
    -------
    TrainingFitState
    """
    workdir = tempfile.TemporaryDirectory(prefix="eosquality_training_")
    indices: dict[str, VectorIndex] = {}
    built: dict[str, VectorIndex] = {}  # molecule-set signature → index
    try:
        for name in console.track(list(columns), "Morgan index, columns"):
            column = columns[name]
            if column.signature in built:
                indices[name] = built[column.signature]
                logger.info(f"training | column {name!r}: shares an index built before")
                continue
            t0 = time.perf_counter()
            built[column.signature] = indices[name] = VectorIndex.build(
                column.smiles,
                pathlib.Path(workdir.name) / _folder(len(built)),
                max_k=min(TRAINING_MAX_K, column.n - 2),
            )
            logger.info(
                f"training | column {name!r}: index built | n={column.n:,} | "
                f"{time.perf_counter() - t0:.1f}s"
            )
    except BaseException:
        workdir.cleanup()  # do not leave a half-built index folder behind
        raise
    return TrainingFitState(
        columns=columns,
        indices=indices,
        eos_id=eos_id,
        version=version,
        _workdir=workdir,
    )


def save_training_state(
    state: TrainingFitState, root: str | pathlib.Path
) -> pathlib.Path:
    """Write ``<root>/training_sets/`` (metadata, ids, one index per distinct set).

    Parameters
    ----------
    state : TrainingFitState
        Fitted training state.
    root : str or pathlib.Path
        Folder to write into.

    Returns
    -------
    pathlib.Path
        The ``training_sets`` folder.
    """
    folder = pathlib.Path(root) / SUBFOLDER
    folder.mkdir(parents=True, exist_ok=True)
    meta_cols, ids, molecules = {}, {}, {}
    keys = state.set_keys
    saved: set[str] = set()  # index folders written so far
    # Columns share an index when they have the same fingerprints, which can
    # hide different stereoisomers: each column keeps its own molecule list,
    # stored once per distinct list.
    lists = state.molecule_keys
    for name, column in state.columns.items():
        sub = keys[name]
        if sub not in saved:
            saved.add(sub)
            target = folder / layout.INDICES_DIR / sub
            source = state.indices[name].index_dir
            if source.resolve() != target.resolve():
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(source, target)
        molecules.setdefault(lists[name], list(column.all_smiles))
        meta_cols[name] = {"folder": sub, "molecules": lists[name]}
        ids[name] = [str(i) for i in column.ids]
    write_json(folder / layout.IDS_FILE, ids)
    write_json(folder / layout.MOLECULES_FILE, molecules)
    write_json(folder / layout.COLUMNS_FILE, meta_cols)
    write_json(
        folder / layout.METADATA_FILE,
        {
            "training_format_version": TRAINING_FORMAT_VERSION,
            "eos_id": state.eos_id,
            "version": state.version,
            "columns": state.column_names,
        },
    )
    return folder


def load_training_state(root: str | pathlib.Path) -> TrainingFitState:
    """Read ``<root>/training_sets/``; rejects other training format versions.

    Parameters
    ----------
    root : str or pathlib.Path
        Folder that contains ``training_sets/``.

    Returns
    -------
    TrainingFitState
        The loaded state; columns measured on the same molecules share one index.
    """
    folder = pathlib.Path(root) / SUBFOLDER
    meta = read_json(folder / layout.METADATA_FILE)
    version = meta.get("training_format_version")
    if version != TRAINING_FORMAT_VERSION:
        raise ArtifactVersionError(
            f"Training artifacts at {folder} use training format {version}; this "
            f"eosquality install reads format {TRAINING_FORMAT_VERSION}. Refit."
        )
    meta_cols = read_json(folder / layout.COLUMNS_FILE)
    ids = read_json(folder / layout.IDS_FILE)
    all_smiles = read_json(folder / layout.MOLECULES_FILE)
    columns: dict[str, TrainingColumn] = {}
    indices: dict[str, VectorIndex] = {}
    loaded: dict[str, VectorIndex] = {}  # index folder → index, shared by columns
    for name in meta["columns"]:
        sub = meta_cols[name]["folder"]
        if sub not in loaded:
            loaded[sub] = VectorIndex.load(folder / layout.INDICES_DIR / sub)
        columns[name] = TrainingColumn(
            name=name,
            smiles=loaded[sub].smiles,
            ids=ids[name],
            all_smiles=all_smiles[meta_cols[name]["molecules"]],
        )
        indices[name] = loaded[sub]
    return TrainingFitState(
        columns=columns,
        indices=indices,
        eos_id=meta.get("eos_id", ""),
        version=meta.get("version", ""),
    )


def _folder(i: int) -> str:
    return layout.set_key(i)
