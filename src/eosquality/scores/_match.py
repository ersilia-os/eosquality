"""What the two match scores share: the run and its result.

``ref_match`` looks a query up in the reference library's keys and
``trn_match`` in the training molecules' keys; only where the known keys come
from differs. See ``_match_keys.py`` for the keys themselves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from eosquality.scores._match_keys import _flags
from eosquality.scores._query import QueryFeatures


@dataclass
class MatchRunResult:
    """Result returned by the ``run`` of a match score."""

    match: pd.Series  # (n_query,) Int64: 1 / 0, NA for unparsable rows
    scaffold: pd.Series  # (n_query,) Int64: 1 / 0, NA for no scaffold
    metadata: dict[str, Any] = field(default_factory=dict)


class MatchScore:
    """Connectivity-layer match of a query against a set of known molecules.

    A mixin for a :class:`~eosquality.scores._base.ScoreComponent` of either
    modality. The class sets :attr:`PREFIX` (``"ref"`` or ``"trn"``) and
    provides the known keys (:meth:`_known_keys`) and their counts
    (``n_molecules``, ``n_scaffolds``).
    """

    PREFIX: ClassVar[str] = ""
    RESULT: ClassVar[type[MatchRunResult]] = MatchRunResult

    def _known_keys(
        self, columns: list[str] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sorted unique molecule and scaffold keys to look queries up in.

        ``columns`` restricts them to the molecules of some output columns,
        for a score whose known molecules depend on the column.
        """
        raise NotImplementedError

    def run(
        self,
        query: pd.DataFrame,
        features: QueryFeatures | None = None,
        columns: list[str] | None = None,
    ) -> MatchRunResult:
        """Flag each query that matches a known molecule or scaffold.

        Parameters
        ----------
        query : pandas.DataFrame
            Needs an ``input`` SMILES column.
        features : QueryFeatures, optional
            The query's features, shared with the other scores (built from
            ``query`` when omitted).
        columns : list of str, optional
            Output columns whose molecules count as known; all by default.
            The reference library is the same for every column, so
            ``ref_match`` ignores it.

        Returns
        -------
        MatchRunResult
        """
        self._check_fitted()
        molecules_known, scaffolds_known = self._known_keys(columns)
        if features is None:
            features = QueryFeatures.from_frame(query)
        rows = np.asarray(features.rows, dtype=int)
        molecules, scaffolds = features.layers
        idx = list(query.index)
        match = pd.Series(pd.NA, index=range(len(idx)), dtype="Int64")
        scaffold = match.copy()
        match.iloc[rows] = _flags(molecules, molecules_known).to_numpy()
        scaffold.iloc[rows] = _flags(scaffolds, scaffolds_known).to_numpy()
        match.index = scaffold.index = idx
        match.name, scaffold.name = f"{self.PREFIX}_match", f"{self.PREFIX}_scaffold"
        return self.RESULT(
            match=match,
            scaffold=scaffold,
            metadata={
                "n_molecules": len(molecules_known),
                "n_scaffolds": len(scaffolds_known),
            },
        )

    @property
    def fit_summary(self) -> str:
        """One line for the fit log.

        Returns
        -------
        str
        """
        return f"{self.n_molecules:,} structures · {self.n_scaffolds:,} scaffolds"
