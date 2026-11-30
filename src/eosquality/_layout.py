"""Names of every folder and file of an artifacts folder (constants only).

One place defines the on-disk layout, so the writers, the readers and the
docs cannot drift apart. See ``docs/diagram.md`` for the tree.
"""

from __future__ import annotations

MANIFEST_FILE = "manifest.json"

# One subfolder per modality, either or both present.
REFERENCE_DIR = "reference_mode"
TRAINING_DIR = "training_mode"

STATE_FILE = "state.json"  # the small JSON header of a score's own folder

# reference_mode/shared/
SHARED_DIR = "shared"
SCHEMA_FILE = "schema.json"
SCALER_FILE = "scaler.json"
METADATA_FILE = "metadata.json"
SELECTED_COLUMNS_FILE = "selected_columns.json"

# reference_mode/typicality/ and reference_mode/extremity/
SELF_AGGREGATES_FILE = "reference_self_aggregates.npy"
COUNT_LUTS_FILE = "count_luts.npy"
DENSITY_HIST_FILE = "density_hist.npy"
COLUMN_TABLES_FILE = "column_tables.npz"

# training_mode/training_sets/
TRAINING_SETS_DIR = "training_sets"
COLUMNS_FILE = "columns.json"
IDS_FILE = "ids.json"
INDICES_DIR = "indices"
# training_mode/training_sets/indices/<set>/
INDEX_FILE = "vector_index.h5"
INDEX_SMILES_FILE = "smiles.csv"
INDEX_ALL_SMILES_FILE = "all_smiles.txt"
INDEX_KNN_FILE = "knn_distances.npy"  # fit-time only, never saved in artifacts

# training_mode/<training score>/
LOO_FILE = "loo_mean_distances.npz"
PHYSCHEM_ARRAYS_FILE = "physchem_domain.npz"
PHYSCHEM_STATE_FILE = "physchem_domain.json"
KEYS_FILE = "connectivity_keys.npz"


def set_key(i: int) -> str:
    """Name of the ``i``-th column, or distinct training set, of an artifact.

    Parameters
    ----------
    i : int
        Zero-based position.

    Returns
    -------
    str
        ``"c000"``, ``"c001"``, …
    """
    return f"c{i:03d}"
