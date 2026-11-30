"""Build a reference library folder from its molecules (maintainers).

What ``eosquality build`` runs. The heavy imports (pandas, RDKit) happen inside
:func:`build_library`, so importing this module stays cheap for the CLI.
"""

from __future__ import annotations

import json
import os
import pathlib
from datetime import UTC, datetime

from eosquality.utils.versions import package_version


def build_library(smiles: list[str], output: str | pathlib.Path, name: str) -> None:
    """Write a library folder: SMILES, metadata, match keys and physchem cache.

    The SMILES are standardised (largest fragment, canonical isomeric) before
    their connectivity layers are taken, exactly as a query's are at run time.
    The folder is written whole or not at all: the files are built in a
    temporary folder next to ``output``, which is renamed to ``output`` only
    once every file is complete, so an interrupted build leaves nothing behind.

    Parameters
    ----------
    smiles : list of str
        Library molecules, in order.
    output : str or pathlib.Path
        Folder to write; it must not exist, or be empty.
    name : str
        Library identity, stored as ``library_name``.

    Raises
    ------
    FileExistsError
        If ``output`` exists and is not an empty folder.
    """
    import shutil
    import tempfile

    import pandas as pd
    from rdkit import __version__ as rdkit_version

    from eosquality.library.physchem_cache import write_cache
    from eosquality.library.reference import KEYS_FILE, METADATA_FILE, SMILES_FILE
    from eosquality.scores._match_keys import _layers, save_keys, unique_keys
    from eosquality.utils.smiles import standardize_all

    final = pathlib.Path(output)
    if final.exists() and (not final.is_dir() or any(final.iterdir())):
        raise FileExistsError(f"{final} already exists and is not an empty folder.")
    final.parent.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(tempfile.mkdtemp(prefix=f".{final.name}.", dir=final.parent))
    umask = os.umask(0)  # mkdtemp makes the folder private (0700); a library is shared
    os.umask(umask)
    work.chmod(0o777 & ~umask)
    try:
        pd.DataFrame({"smiles": smiles}).to_csv(work / SMILES_FILE, index=False)
        standardised = [s for s in standardize_all(smiles) if s]
        molecules, scaffolds = _layers(standardised, "library InChIKey layers")
        molecule_keys, scaffold_keys = unique_keys(molecules), unique_keys(scaffolds)
        save_keys(work / KEYS_FILE, molecule_keys, scaffold_keys)
        n_physchem = write_cache(work, standardised)
        metadata = {
            "n_samples": len(smiles),
            "n_unparsable": len(smiles) - len(standardised),
            "n_molecule_keys": int(len(molecule_keys)),
            "n_scaffold_keys": int(len(scaffold_keys)),
            "n_physchem": n_physchem,
            "rdkit_version": rdkit_version,
            "eosquality_version": package_version(),
            "build_timestamp": datetime.now(tz=UTC).isoformat(),
            "library_name": name,
        }
        with open(work / METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        if final.exists():
            final.rmdir()  # empty, checked above
        work.rename(final)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
