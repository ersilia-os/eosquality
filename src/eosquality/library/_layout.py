"""Names of the files of a reference library folder (constants only).

One definition for the code that builds a library (``build``), fetches it
(``download``), validates it (``identity``) and reads it (``reference``,
``physchem_cache``), so that a file added by the build cannot be forgotten by
the others.
"""

from __future__ import annotations

SMILES_FILE = "smiles.csv"
METADATA_FILE = "metadata.json"
KEYS_FILE = "connectivity_keys.npz"
# The files without which a folder is not a library.
REQUIRED_FILES = (SMILES_FILE, METADATA_FILE, KEYS_FILE)

HASHES_FILE = "physchem_hashes.npy"
MATRIX_FILE = "physchem_raw.npy"
# The physchem descriptor cache: fetched too, but a library works without it.
CACHE_FILES = (HASHES_FILE, MATRIX_FILE)
