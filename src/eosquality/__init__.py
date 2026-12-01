"""eosquality: assess the quality of query data against a fitted reference population."""

from eosquality._registry import ALL_SCORES

# The public classes are resolved on first access (PEP 562): importing them
# eagerly pulls in pandas, scikit-learn, SciPy and RDKit (about 2 s), which
# the CLI must not pay just to parse its arguments.
_LAZY = {
    "ErsiliaQuality": "eosquality.quality",
    "RunResult": "eosquality.results",
    **{
        name: "eosquality.scores"
        for name in (
            "Extremity",
            "PercentileRunResult",
            "ReferenceMatch",
            "ReferenceMatchRunResult",
            "Typicality",
        )
    },
}


def __getattr__(name: str):
    """Import a public class on first access.

    Parameters
    ----------
    name : str
        Attribute name.

    Returns
    -------
    object
        The class.

    Raises
    ------
    AttributeError
        If ``name`` is not a public attribute.
    """
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'eosquality' has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Module attributes, including the lazily imported classes.

    Returns
    -------
    list of str
    """
    return sorted(set(globals()) | set(_LAZY))


def set_verbosity(verbose: bool) -> None:
    """Turn the step-by-step output and DEBUG logs on, or back to warnings only.

    Parameters
    ----------
    verbose : bool
        ``True`` for the curated step output (as in the CLI) and DEBUG
        messages; ``False`` for warnings only.
    """
    from eosquality.utils.logging import logger

    logger.set_verbosity(verbose)


def catalog():
    """The pre-fitted Ersilia Model Hub models available in the public store.

    The store is read over plain HTTPS, for the reference library of this
    release. Download a model with :func:`fetch`.

    Returns
    -------
    pandas.DataFrame
        One row per stored file, sorted by model then version: ``eos_id``,
        ``version``, ``eosquality_version`` (the version the model was fitted
        with, from the file's manifest), ``size`` (bytes), ``modified``
        (upload time, UTC) and ``url``.

    Raises
    ------
    eosquality.store.StoreError
        If the store cannot be read.
    """
    import pandas as pd

    from eosquality.store import list_models

    columns = ["eos_id", "version", "eosquality_version", "size", "modified", "url"]
    table = pd.DataFrame(
        [[getattr(entry, c) for c in columns] for entry in list_models(manifests=True)],
        columns=columns,
    )
    table["size"] = table["size"].astype("int64")
    table["modified"] = pd.to_datetime(table["modified"], utc=True)
    return table


def fetch(model: str, output_dir=".", *, version: str | None = None, force=False):
    """Download a pre-fitted model's artifacts file from the public store.

    Parameters
    ----------
    model : str
        ``"eos4e40"`` (its highest version in the store) or ``"eos4e40_v1"``.
    output_dir : str or os.PathLike, optional
        Folder to write into (created if missing); default the current one.
    version : str, optional
        The version, as an alternative to naming it in ``model``.
    force : bool, optional
        Download again, replacing a file already there.

    Returns
    -------
    pathlib.Path
        The ``<eos_id>_<vN>_domain.zip`` file, ready for
        ``ErsiliaQuality.load``.

    Raises
    ------
    eosquality.store.StoreError
        If the store has no such model or version, or the download fails.
    """
    from eosquality.store import fetch_model

    return fetch_model(model, output_dir, version=version, force=force)


def set_log_level(level: str) -> None:
    """Set the package log level (e.g. ``"INFO"`` to see progress messages).

    Parameters
    ----------
    level : str
        A loguru level name such as ``"DEBUG"``, ``"INFO"`` or ``"WARNING"``.
    """
    from eosquality.utils.logging import logger

    logger.set_level(level)


__all__ = [
    "ALL_SCORES",
    "ErsiliaQuality",
    "RunResult",
    "Typicality",
    "Extremity",
    "ReferenceMatch",
    "PercentileRunResult",
    "ReferenceMatchRunResult",
    "catalog",
    "fetch",
    "set_log_level",
    "set_verbosity",
]
