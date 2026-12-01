"""What a run reports about its query and its scores (warnings, summary table)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from eosquality.scores._query import QueryFeatures
from eosquality.utils import console
from eosquality.utils.logging import logger


def warn_invalid_smiles(query: pd.DataFrame, features: QueryFeatures) -> None:
    """Warn once, naming the rows, when query SMILES are missing or unparsable.

    Parameters
    ----------
    query : pandas.DataFrame
        The query, with its ``input`` column.
    features : QueryFeatures
        The standardised query; ``rows`` are the positions that parsed.
    """
    n_bad = features.n_rows - len(features.smiles)
    if not n_bad:
        return
    bad = np.setdiff1d(np.arange(features.n_rows), features.rows)
    labels = query["key"] if "key" in query.columns else pd.Series(query.index)
    shown = ", ".join(str(labels.iloc[i]) for i in bad[:5])
    logger.warning(
        f"{n_bad:,} query row(s) have a missing or unparsable SMILES "
        f"({shown}{', …' if n_bad > 5 else ''}); their structure-based scores "
        "(match flags and training scores) are NaN."
    )


def score_table(scores: pd.DataFrame) -> None:
    """Print the distribution of each calibrated score (curated output only).

    Parameters
    ----------
    scores : pandas.DataFrame
        The scores table of a run.
    """
    names = [
        c
        for c in scores.columns
        if pd.api.types.is_numeric_dtype(scores[c])
        and not pd.api.types.is_bool_dtype(scores[c])
        and not c.endswith(("_raw", "_log"))
    ]
    console.table(
        ("score", "mean", "median", "min", "max"),
        [
            (
                c,
                *(
                    f"{getattr(scores[c].astype(float), f)():.3f}"
                    for f in ("mean", "median", "min", "max")
                ),
            )
            for c in names
        ],
        title="Score summary",
    )
