"""Reading and writing the files of an artifacts package.

Every artifact file goes through these helpers, so that the same fit gives
the same bytes on every machine: text is UTF-8 with ``\\n`` line ends
whatever the locale, and ``.npz`` archives carry no timestamps.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import zipfile
from typing import Any

_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)  # the earliest date a zip member can carry
_HASH_CHUNK = 1 << 20


def write_json(path: pathlib.Path, payload: Any) -> None:
    """Write ``payload`` as indented UTF-8 JSON.

    Parameters
    ----------
    path : pathlib.Path
        Target file.
    payload : Any
        JSON-serialisable content.
    """
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def read_json(path: pathlib.Path) -> Any:
    """Read a UTF-8 JSON file.

    Parameters
    ----------
    path : pathlib.Path
        File written by :func:`write_json`.

    Returns
    -------
    Any
        The parsed content.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_lines(path: pathlib.Path, lines: list[str]) -> None:
    """Write one string per line (UTF-8, ``\\n``); for SMILES, which have no line breaks.

    Parameters
    ----------
    path : pathlib.Path
        Target file.
    lines : list of str
        The strings, in order.
    """
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{line}\n" for line in lines)


def read_lines(path: pathlib.Path) -> list[str]:
    """Read the strings written by :func:`write_lines`.

    Parameters
    ----------
    path : pathlib.Path
        File written by :func:`write_lines`.

    Returns
    -------
    list of str
    """
    with open(path, encoding="utf-8", newline="\n") as f:
        return f.read().splitlines()


def save_arrays(path: pathlib.Path, arrays: dict[str, Any]) -> None:
    """Write named arrays as a compressed ``.npz`` that ``numpy.load`` reads.

    Unlike ``numpy.savez_compressed`` the members carry a fixed date, so the
    same arrays always give the same file. Nothing is pickled.

    Parameters
    ----------
    path : pathlib.Path
        Target ``.npz`` file.
    arrays : dict of str to array-like
        Member name → array.
    """
    import numpy as np

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, array in arrays.items():
            member = zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_EPOCH)
            member.compress_type = zipfile.ZIP_DEFLATED
            member.external_attr = 0o644 << 16
            with archive.open(member, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(array), allow_pickle=False)


def file_digest(path: pathlib.Path) -> str:
    """SHA-256 of a file, as a hex string.

    Parameters
    ----------
    path : pathlib.Path
        File to hash.

    Returns
    -------
    str
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def pack_folder(folder: pathlib.Path, target: pathlib.Path) -> None:
    """Write every file of ``folder`` into one zip, at the zip's root.

    Entries are sorted and carry a fixed date, so the same files always give
    the same zip. The zip is written next to ``target`` and renamed once
    complete: an interrupted save leaves no half-written package.

    Parameters
    ----------
    folder : pathlib.Path
        Folder to pack.
    target : pathlib.Path
        Zip file to write.
    """
    partial = target.with_name(target.name + ".partial")
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(p for p in folder.rglob("*") if p.is_file()):
                member = zipfile.ZipInfo(
                    path.relative_to(folder).as_posix(), date_time=_ZIP_EPOCH
                )
                member.compress_type = zipfile.ZIP_DEFLATED
                member.external_attr = 0o644 << 16
                with open(path, "rb") as src, archive.open(member, "w") as dst:
                    while chunk := src.read(_HASH_CHUNK):
                        dst.write(chunk)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def unpack_zip(source: pathlib.Path, folder: pathlib.Path) -> None:
    """Extract a zip written by :func:`pack_folder` into ``folder``.

    Parameters
    ----------
    source : pathlib.Path
        Zip file.
    folder : pathlib.Path
        Existing, empty destination folder.

    Raises
    ------
    ValueError
        If a member would be written outside ``folder``.
    """
    root = folder.resolve()
    with zipfile.ZipFile(source) as archive:
        for member in archive.namelist():
            if not (root / member).resolve().is_relative_to(root):
                raise ValueError(f"{source} has an unsafe member path: {member!r}.")
        archive.extractall(folder)
