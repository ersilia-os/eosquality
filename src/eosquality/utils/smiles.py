"""SMILES standardisation: the one definition of "the same molecule" as text.

Used wherever molecules are compared or described: the library build, the
training sets and every query.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from rdkit import Chem, rdBase

from eosquality.utils.parallel import map_rows

# Below this many molecules a process pool costs more than it saves (each worker
# imports RDKit); ``standardize_all`` spreads larger lists inside ``parallel.workers``.
_STANDARDIZE_MIN_PARALLEL = 20_000


def standardize(smiles: str) -> str | None:
    """Largest fragment, then RDKit canonical isomeric SMILES; ``None`` if unparsable.

    Used to match training molecules with queries: salt and solvent forms of
    the same parent molecule map to one standardised SMILES. Surrounding
    whitespace is ignored; a SMILES with whitespace inside is rejected (RDKit
    would read what follows as the molecule's name and keep a fragment).
    """
    if not isinstance(smiles, str):
        return None
    smiles = smiles.strip()
    if not smiles or len(smiles.split()) > 1:
        return None
    with rdBase.BlockLogs():  # RDKit's sanitisation notes are not actionable here
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        frags = Chem.GetMolFrags(mol, asMols=True)
        if len(frags) > 1:
            mol = max(frags, key=lambda m: (m.GetNumHeavyAtoms(), Chem.MolToSmiles(m)))
        return Chem.MolToSmiles(mol)


def standardize_all(smiles: Sequence) -> list[str | None]:
    """:func:`standardize` of every SMILES, in order (parallel inside ``workers``).

    Parameters
    ----------
    smiles : sequence
        SMILES strings (anything else standardises to ``None``).

    Returns
    -------
    list of str or None
    """
    out = np.empty(len(smiles), dtype=object)
    map_rows(
        standardize,
        smiles,
        out,
        label="standardise",
        min_items=_STANDARDIZE_MIN_PARALLEL,
    )
    return out.tolist()
