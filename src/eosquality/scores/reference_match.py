"""Exact-structure and scaffold match against the reference library.

Reference modality, X only: the molecules of the **reference library** (about
1.35M), not the model's behaviour on them. Two 1/0 flags per query:

- ``ref_match``: 1 when the query's InChIKey **connectivity layer** (the first
  14 characters, the hash of the heavy-atom skeleton and hydrogens) equals that
  of a library molecule: the same compound ignoring stereochemistry, isotopes,
  charge state and mobile-hydrogen tautomerism.
- ``ref_scaffold``: 1 when the connectivity layer of the query's Murcko
  scaffold equals that of some library molecule's scaffold. It is missing
  (``NA``, an empty CSV cell) for a query with no scaffold, such as an acyclic
  molecule, because the question has no answer there, and is not 0.

Both are missing for an unparsable query. They are exact set lookups with no
calibration, and they do not depend on the model: the keys are computed once
per library (``eosquality build``) and live in the library folder, not in each
model's artifacts. The artifact records only which library it was fitted
against; the keys are read from that library when the score first runs.
"""

from __future__ import annotations

import pathlib
import time

import numpy as np
import pandas as pd

from eosquality._files import write_json
from eosquality._layout import STATE_FILE
from eosquality.library.reference import ReferenceLibrary
from eosquality.scores._base import ReferenceComponent, read_json
from eosquality.scores._match import MatchRunResult, MatchScore
from eosquality.shared.state import SharedFitState

SUBFOLDER = "match"


class ReferenceMatchRunResult(MatchRunResult):
    """Result returned by :meth:`ReferenceMatch.run`."""


class ReferenceMatch(MatchScore, ReferenceComponent):
    """Connectivity-layer match of a query against the reference library."""

    NAME = SUBFOLDER
    PREFIX = "ref"
    RESULT = ReferenceMatchRunResult

    def __init__(self) -> None:
        super().__init__()
        self._library: ReferenceLibrary | None = None
        self._n_molecules: int | None = None
        self._n_scaffolds: int | None = None

    def fit(
        self,
        reference: pd.DataFrame | None = None,
        *,
        shared: SharedFitState,
        library: ReferenceLibrary,
    ) -> ReferenceMatch:
        """Bind to a reference library (its keys are computed by ``build``).

        Parameters
        ----------
        reference : pandas.DataFrame, optional
            Unused; accepted for a uniform component interface.
        shared : SharedFitState
            Shared state (it records the library the artifacts belong to).
        library : ReferenceLibrary
            The library whose match keys are used.

        Returns
        -------
        ReferenceMatch
            ``self``, fitted.
        """
        t0 = time.perf_counter()
        self._shared = shared
        self._library = library
        molecules, scaffolds = library.match_keys()
        self._n_molecules, self._n_scaffolds = len(molecules), len(scaffolds)
        self._finish_fit(t0)
        return self

    def _known_keys(
        self, columns: list[str] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._resolve_library().match_keys()

    def _resolve_library(self) -> ReferenceLibrary:
        """The library bound at fit time, or the one the artifacts name."""
        if self._library is None:
            meta = self.shared_.metadata
            self._library = ReferenceLibrary.load(meta.library_path or None)
            if not meta.library_path and self._library.library_name != meta.library_id:
                from eosquality.exceptions import IncompatibleArtifactsError

                raise IncompatibleArtifactsError(
                    f"Artifacts were fit against reference library "
                    f"{meta.library_id!r} but the library found is "
                    f"{self._library.library_name!r}. Install a compatible "
                    "eosquality release or refit."
                )
        return self._library

    def _save_own(self, folder: pathlib.Path) -> None:
        write_json(
            folder / STATE_FILE,
            {"n_molecules": self.n_molecules, "n_scaffolds": self.n_scaffolds},
        )

    def _load_own(self, folder: pathlib.Path) -> None:
        state = read_json(folder / STATE_FILE, self.NAME)
        self._n_molecules = int(state["n_molecules"])
        self._n_scaffolds = int(state["n_scaffolds"])

    @property
    def is_fitted_(self) -> bool:
        """Whether the component is fitted (or loaded).

        Returns
        -------
        bool
        """
        return (
            self._shared is not None
            and self._n_molecules is not None
            and self._n_scaffolds is not None
        )

    @property
    def n_molecules(self) -> int:
        """Number of distinct library connectivity layers.

        Returns
        -------
        int
        """
        self._check_fitted()
        assert self._n_molecules is not None
        return self._n_molecules

    @property
    def n_scaffolds(self) -> int:
        """Number of distinct library scaffold connectivity layers.

        Returns
        -------
        int
        """
        self._check_fitted()
        assert self._n_scaffolds is not None
        return self._n_scaffolds
