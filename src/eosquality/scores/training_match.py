"""Exact-structure and scaffold match against the model's training sets.

Training modality, X only. Two 1/0 flags per query, over the union of the
training molecules of the output columns a run combines (all of them by
default):

- ``trn_match``: 1 when the query's InChIKey **connectivity layer** (the first
  14 characters, the hash of the heavy-atom skeleton and hydrogens) equals that
  of a training molecule. It is the same compound ignoring stereochemistry,
  isotopes, charge state and mobile-hydrogen tautomerism, so it catches ionised
  forms, enantiomers and tautomers that a SMILES comparison would miss.
- ``trn_scaffold``: 1 when the connectivity layer of the query's Murcko
  scaffold equals that of some training molecule's scaffold. It is missing
  (``NA``, an empty CSV cell) for a query with no scaffold, such as an
  acyclic molecule, because the question has no answer there, and is not 0.

Both are missing for an unparsable query. Unlike ``trn_tanimoto`` and
``trn_physchem`` they are exact set lookups, with no calibration.
"""

from __future__ import annotations

import pathlib
import time

import numpy as np

from eosquality._columns import resolve_columns
from eosquality._files import save_arrays, write_json
from eosquality._layout import KEYS_FILE, STATE_FILE
from eosquality.scores._base import TrainingComponent, read_json, require_file
from eosquality.scores._match import MatchRunResult, MatchScore
from eosquality.scores._match_keys import (
    _layers,
    _scaffold,  # noqa: F401  (re-exported: the scaffold helper used by the tests)
    connectivity_layer,  # noqa: F401  (re-exported)
    unique_keys,
)
from eosquality.training.state import TrainingFitState

SUBFOLDER = "training_match"


class TrainingMatchRunResult(MatchRunResult):
    """Result returned by :meth:`TrainingMatch.run`."""


class TrainingMatch(MatchScore, TrainingComponent):
    """Connectivity-layer match of a query against the training molecules.

    The keys of every column are kept once, as a sorted union, with one
    membership row per distinct molecule list
    (:attr:`TrainingFitState.molecule_keys`), so a run can look a query up in
    the molecules of a subset of the columns.
    """

    NAME = SUBFOLDER
    PREFIX = "trn"
    RESULT = TrainingMatchRunResult

    def __init__(self) -> None:
        super().__init__()
        self._molecules: np.ndarray | None = None  # sorted unique layers
        self._scaffolds: np.ndarray | None = None
        # Per distinct molecule list, which of the keys above it holds (bool).
        self._molecule_sets: np.ndarray | None = None  # (n_lists, n_molecules)
        self._scaffold_sets: np.ndarray | None = None  # (n_lists, n_scaffolds)
        self._rows: dict[str, int] | None = None  # column → row of the two above

    def fit(self, *, training: TrainingFitState) -> TrainingMatch:
        """Collect the connectivity layers of every training molecule.

        Parameters
        ----------
        training : TrainingFitState
            Training sets of every output column.

        Returns
        -------
        TrainingMatch
            ``self``, fitted.
        """
        t0 = time.perf_counter()
        self._training = training
        smiles = sorted(
            {s for n in training.column_names for s in training.columns[n].all_smiles}
        )
        molecules, scaffolds = _layers(smiles)
        self._molecules, self._scaffolds = (
            unique_keys(molecules),
            unique_keys(scaffolds),
        )
        position = {s: i for i, s in enumerate(smiles)}
        lists = training.molecule_keys
        order = list(dict.fromkeys(lists.values()))
        self._rows = {name: order.index(lists[name]) for name in training.column_names}
        first = {lists[name]: name for name in reversed(training.column_names)}
        members = [
            [position[s] for s in training.columns[first[key]].all_smiles]
            for key in order
        ]
        self._molecule_sets = _membership(self._molecules, molecules, members)
        self._scaffold_sets = _membership(self._scaffolds, scaffolds, members)
        self._finish_fit(t0)
        return self

    def _known_keys(
        self, columns: list[str] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self._molecules is not None and self._scaffolds is not None
        assert self._molecule_sets is not None and self._scaffold_sets is not None
        assert self._rows is not None
        names = resolve_columns(columns, list(self._rows))
        rows = sorted({self._rows[name] for name in names})
        return (
            self._molecules[self._molecule_sets[rows].any(axis=0)],
            self._scaffolds[self._scaffold_sets[rows].any(axis=0)],
        )

    def _save_own(self, folder: pathlib.Path) -> None:
        assert self._molecules is not None and self._scaffolds is not None
        assert self._molecule_sets is not None and self._scaffold_sets is not None
        assert self._rows is not None
        save_arrays(
            folder / KEYS_FILE,
            {
                "molecules": self._molecules,
                "scaffolds": self._scaffolds,
                "molecule_sets": np.packbits(self._molecule_sets, axis=1),
                "scaffold_sets": np.packbits(self._scaffold_sets, axis=1),
            },
        )
        write_json(
            folder / STATE_FILE, {"columns": list(self._rows), "sets": self._rows}
        )

    def _load_own(self, folder: pathlib.Path) -> None:
        state = read_json(folder / STATE_FILE, self.NAME)
        self._check_columns(state["columns"], self.training_.column_names, STATE_FILE)
        with np.load(
            require_file(folder / KEYS_FILE, self.NAME), allow_pickle=False
        ) as arrays:
            self._molecules, self._scaffolds = arrays["molecules"], arrays["scaffolds"]
            self._molecule_sets = _unpacked(
                arrays["molecule_sets"], len(self._molecules)
            )
            self._scaffold_sets = _unpacked(
                arrays["scaffold_sets"], len(self._scaffolds)
            )
        self._rows = {name: int(state["sets"][name]) for name in state["columns"]}

    @property
    def is_fitted_(self) -> bool:
        """Whether the component is fitted (or loaded).

        Returns
        -------
        bool
        """
        return (
            self._molecules is not None
            and self._scaffolds is not None
            and self._molecule_sets is not None
            and self._scaffold_sets is not None
            and self._rows is not None
        )

    @property
    def n_molecules(self) -> int:
        """Number of distinct training connectivity layers.

        Returns
        -------
        int
        """
        self._check_fitted()
        assert self._molecules is not None
        return len(self._molecules)

    @property
    def n_scaffolds(self) -> int:
        """Number of distinct training scaffold connectivity layers.

        Returns
        -------
        int
        """
        self._check_fitted()
        assert self._scaffolds is not None
        return len(self._scaffolds)


def _membership(
    known: np.ndarray, layers: np.ndarray, members: list[list[int]]
) -> np.ndarray:
    """Which of the ``known`` keys each molecule list holds.

    Parameters
    ----------
    known : numpy.ndarray
        Sorted unique keys of every training molecule.
    layers : numpy.ndarray
        Key of each training molecule (``""`` where it has none).
    members : list of list of int
        Per molecule list, the positions of its molecules in ``layers``.

    Returns
    -------
    numpy.ndarray
        ``(len(members), len(known))`` bool.
    """
    out = np.zeros((len(members), len(known)), dtype=bool)
    for row, positions in enumerate(members):
        out[row] = np.isin(known, unique_keys(layers[positions]))
    return out


def _unpacked(bits: np.ndarray, n: int) -> np.ndarray:
    """The bool rows that ``numpy.packbits(..., axis=1)`` packed, ``n`` wide."""
    return np.unpackbits(bits, axis=1, count=n).astype(bool)
