"""Installed version of a package, for provenance records and compatibility checks."""

from __future__ import annotations

import importlib.metadata

UNKNOWN = "unknown"


def package_version(name: str = "eosquality") -> str:
    """Version of an installed package.

    Parameters
    ----------
    name : str, optional
        Distribution name.

    Returns
    -------
    str
        The version, or ``"unknown"`` when the package is not installed (for
        eosquality itself: when it runs from a source tree).
    """
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return UNKNOWN
