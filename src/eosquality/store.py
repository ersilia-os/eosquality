"""The public store of pre-fitted Ersilia Model Hub models: list and download.

Maintainers fit a Hub model and upload its ``<eos_id>_<vN>_domain.zip`` with
eosvc (``scripts/build_quality.sh``). Reading the store needs none of that: the
files are public objects, listed and downloaded here over plain HTTPS.

The store has one folder per reference library, and a release reads the folder
of its own library only::

    <base url>/<library>/<eos_id>_<vN>_domain.zip

``EOSQUALITY_STORE_BASE_URL`` replaces the base URL (a staging bucket).
"""

from __future__ import annotations

import io
import json
import os
import pathlib
import re
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from eosquality._layout import MANIFEST_FILE, PACKAGE_SUFFIX
from eosquality.library.identity import library_dirname
from eosquality.utils.remote import (
    RemoteError,
    download_file,
    download_progress,
    read_range,
    read_text,
)

# Where `eosvc upload --path output/<library>/<file>` puts the files of this
# repository; clients read it over plain HTTPS.
DEFAULT_STORE_BASE_URL: str = "https://eosvc-public.s3.amazonaws.com/eosquality/output/"

# A stored file is named after its model alone, with no prefix.
_STORED_STEM_RE = re.compile(r"(eos\d[A-Za-z0-9]{3})_(v\d+)")
_MODEL_RE = re.compile(r"(eos\d[A-Za-z0-9]{3})(?:_(v\d+))?")

# A zip's directory is at its end: this much of the tail is read in one request.
_TAIL_BYTES = 64 * 1024
# Manifests are read a few files at a time; each is two or three small requests.
_MANIFEST_THREADS = 8


class StoreError(RemoteError):
    """Raised when the store cannot be read or does not hold what was asked."""


@dataclass(frozen=True)
class StoreEntry:
    """One pre-fitted model in the store.

    Attributes
    ----------
    eos_id : str
        Model identifier, e.g. ``"eos4e40"``.
    version : str
        Model version, e.g. ``"v1"``.
    size : int
        File size in bytes.
    modified : str
        Upload time, ISO 8601 in UTC, as the store reports it.
    url : str
        Where the file is downloaded from.
    eosquality_version : str or None
        The eosquality version the model was fitted with, from the file's
        manifest; ``None`` when the manifests were not read
        (``list_models(manifests=False)``) or this one could not be.
    """

    eos_id: str
    version: str
    size: int
    modified: str
    url: str
    eosquality_version: str | None = None

    @property
    def filename(self) -> str:
        """The file's name, ``<eos_id>_<vN>_domain.zip``.

        Returns
        -------
        str
        """
        return f"{self.eos_id}_{self.version}{PACKAGE_SUFFIX}"


def store_base_url() -> str:
    """Base URL of the store, with a trailing slash.

    Returns
    -------
    str
        ``EOSQUALITY_STORE_BASE_URL`` if set, else the public store.
    """
    url = os.environ.get("EOSQUALITY_STORE_BASE_URL", DEFAULT_STORE_BASE_URL)
    return url if url.endswith("/") else url + "/"


def _version_number(version: str) -> int:
    """``10`` for ``"v10"``, so versions sort as numbers."""
    return int(version[1:])


def _listing_url(folder_url: str, token: str | None) -> str:
    """The S3 ``ListObjectsV2`` request for the keys under ``folder_url``."""
    parts = urllib.parse.urlsplit(folder_url)
    query = {"list-type": "2", "prefix": urllib.parse.unquote(parts.path.lstrip("/"))}
    if token:
        query["continuation-token"] = token
    return urllib.parse.urlunsplit(
        (parts.scheme, parts.netloc, "/", urllib.parse.urlencode(query), "")
    )


class _RemoteFile(io.RawIOBase):
    """A stored file read by byte ranges, so ``zipfile`` can open it in place.

    Only what is asked for is downloaded: the tail (the zip's directory) in
    one request, kept, and then the members that are read.
    """

    def __init__(self, url: str, size: int) -> None:
        super().__init__()
        self._url = url
        self._size = size
        self._pos = 0
        self._tail_start = max(0, size - _TAIL_BYTES)
        self._tail: bytes | None = None

    def seekable(self) -> bool:
        """Whether the file supports ``seek``.

        Returns
        -------
        bool
            Always ``True``.
        """
        return True

    def readable(self) -> bool:
        """Whether the file supports ``read``.

        Returns
        -------
        bool
            Always ``True``.
        """
        return True

    def tell(self) -> int:
        """The current position.

        Returns
        -------
        int
        """
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move to a position.

        Parameters
        ----------
        offset : int
            Offset, relative to ``whence``.
        whence : int, optional
            ``io.SEEK_SET``, ``io.SEEK_CUR`` or ``io.SEEK_END``.

        Returns
        -------
        int
            The new position.
        """
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}
        self._pos = max(0, base[whence] + offset)
        return self._pos

    def read(self, n: int = -1) -> bytes:
        """Read up to ``n`` bytes from the current position.

        Parameters
        ----------
        n : int, optional
            Number of bytes; negative for the rest of the file.

        Returns
        -------
        bytes
        """
        end = self._size if n is None or n < 0 else min(self._size, self._pos + n)
        start, self._pos = self._pos, max(self._pos, end)
        if start >= end:
            return b""
        if start >= self._tail_start:
            if self._tail is None:
                self._tail = read_range(
                    self._url, self._tail_start, self._size - self._tail_start
                )
            return self._tail[start - self._tail_start : end - self._tail_start]
        return read_range(self._url, start, end - start)


def _fitted_with(entry: StoreEntry) -> str | None:
    """The eosquality version in the manifest of a stored file, if readable."""
    try:
        with zipfile.ZipFile(_RemoteFile(entry.url, entry.size)) as package:
            manifest = json.loads(package.read(MANIFEST_FILE))
        return manifest["versions"]["eosquality"]
    except (RemoteError, zipfile.BadZipFile, KeyError, TypeError, ValueError):
        return None


def list_models(
    library: str | None = None, *, manifests: bool = False
) -> list[StoreEntry]:
    """The pre-fitted models the store holds for a reference library.

    Parameters
    ----------
    library : str, optional
        Library folder name; default the library of the installed release.
    manifests : bool, optional
        Also read each file's manifest, for the eosquality version it was
        fitted with (a few small range requests per file, nothing is
        downloaded in full). Off by default: the listing alone is one request.

    Returns
    -------
    list of StoreEntry
        Sorted by model identifier, then version (as a number). Files that are
        not named ``<eos_id>_<vN>_domain.zip`` are left out.

    Raises
    ------
    StoreError
        If the store cannot be read.
    """
    folder_url = f"{store_base_url()}{library or library_dirname()}/"
    entries: list[StoreEntry] = []
    token: str | None = None
    while True:
        url = _listing_url(folder_url, token)
        try:
            root = ET.fromstring(read_text(url))
        except RemoteError as exc:
            raise StoreError(f"could not list the store: {exc}") from exc
        except ET.ParseError as exc:
            raise StoreError(f"the store listing at {url} is not valid XML") from exc
        for item in root.findall("{*}Contents"):
            name = (item.findtext("{*}Key") or "").rsplit("/", 1)[-1]
            match = _STORED_STEM_RE.fullmatch(name.removesuffix(PACKAGE_SUFFIX))
            if not name.endswith(PACKAGE_SUFFIX) or match is None:
                continue
            entries.append(
                StoreEntry(
                    eos_id=match.group(1),
                    version=match.group(2),
                    size=int(item.findtext("{*}Size") or 0),
                    modified=item.findtext("{*}LastModified") or "",
                    url=folder_url + name,
                )
            )
        token = root.findtext("{*}NextContinuationToken")
        if not token:
            break
    entries.sort(key=lambda e: (e.eos_id, _version_number(e.version)))
    if manifests and entries:
        with ThreadPoolExecutor(_MANIFEST_THREADS) as pool:
            fitted = list(pool.map(_fitted_with, entries))
        entries = [
            replace(e, eosquality_version=v)
            for e, v in zip(entries, fitted, strict=True)
        ]
    return entries


def resolve(
    entries: list[StoreEntry], model: str, version: str | None = None
) -> StoreEntry:
    """The stored file a model name refers to.

    Parameters
    ----------
    entries : list of StoreEntry
        The store's content (:func:`list_models`).
    model : str
        ``"eos4e40"`` (its highest version) or ``"eos4e40_v1"``.
    version : str, optional
        The version, as an alternative to naming it in ``model``.

    Returns
    -------
    StoreEntry

    Raises
    ------
    StoreError
        If the name is not a model name, or the store has no such model or
        version.
    """
    match = _MODEL_RE.fullmatch(model.removesuffix(PACKAGE_SUFFIX))
    if match is None:
        raise StoreError(
            f"{model!r} is not a model name; use an identifier, optionally with "
            "its version (e.g. 'eos4e40' or 'eos4e40_v1')."
        )
    eos_id, named = match.groups()
    if version is not None and re.fullmatch(r"v\d+", version) is None:
        raise StoreError(f"invalid version {version!r}; expected e.g. 'v1'.")
    if named and version and named != version:
        raise StoreError(f"{model!r} names {named}, but version {version} was asked.")
    wanted = named or version
    stored = [e for e in entries if e.eos_id == eos_id]
    if not stored:
        raise StoreError(
            f"the store has no pre-fitted model {eos_id}; "
            "'eosquality catalog' lists those it has."
        )
    if wanted is None:
        return max(stored, key=lambda e: _version_number(e.version))
    for entry in stored:
        if entry.version == wanted:
            return entry
    versions = ", ".join(e.version for e in stored)
    raise StoreError(f"the store has no {eos_id} {wanted}; it has {versions}.")


def _check_package(path: pathlib.Path, entry: StoreEntry) -> None:
    """Raise unless ``path`` is the artifacts file of ``entry``'s model."""
    try:
        with zipfile.ZipFile(path) as package:
            manifest = json.loads(package.read(MANIFEST_FILE))
    except (zipfile.BadZipFile, KeyError, ValueError) as exc:
        raise StoreError(
            f"the file downloaded from {entry.url} is not an artifacts file."
        ) from exc
    found = (manifest.get("eos_id"), manifest.get("version"))
    if found != (entry.eos_id, entry.version):
        raise StoreError(
            f"the file downloaded from {entry.url} is of model {found[0]} "
            f"{found[1]}, not {entry.eos_id} {entry.version}."
        )


def fetch_entry(
    entry: StoreEntry,
    output_dir: str | os.PathLike = ".",
    *,
    force: bool = False,
) -> tuple[pathlib.Path, bool]:
    """Download one stored file into ``output_dir``.

    The file is written under a temporary name and renamed once it is complete
    and checked, so a failed download leaves nothing behind.

    Parameters
    ----------
    entry : StoreEntry
        The file to download.
    output_dir : str or os.PathLike, optional
        Folder to write into (created if missing); default the current one.
    force : bool, optional
        Download again, replacing a file already there.

    Returns
    -------
    tuple of (pathlib.Path, bool)
        The file's path, and whether it was downloaded (``False`` when the
        same file was already there).

    Raises
    ------
    StoreError
        If the download fails, the file is not this model's artifacts file, or
        another file of that name is in the way.
    """
    folder = pathlib.Path(output_dir)
    target = folder / entry.filename
    if target.exists() and not force:
        if target.stat().st_size == entry.size:
            return target, False
        raise StoreError(
            f"{target} exists and is not the stored file "
            f"({target.stat().st_size:,} bytes, the store has {entry.size:,}); "
            "use force to replace it."
        )
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f".{entry.filename}.part"
    try:
        with download_progress() as progress:
            download_file(entry.url, partial, progress, error=StoreError)
        _check_package(partial, entry)
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target, True


def fetch_model(
    model: str,
    output_dir: str | os.PathLike = ".",
    *,
    version: str | None = None,
    force: bool = False,
) -> pathlib.Path:
    """Download a pre-fitted model's artifacts file from the store.

    Parameters
    ----------
    model : str
        ``"eos4e40"`` (its highest version) or ``"eos4e40_v1"``.
    output_dir : str or os.PathLike, optional
        Folder to write into (created if missing); default the current one.
    version : str, optional
        The version, as an alternative to naming it in ``model``.
    force : bool, optional
        Download again, replacing a file already there.

    Returns
    -------
    pathlib.Path
        The ``<eos_id>_<vN>_domain.zip`` file, ready for ``ErsiliaQuality.load``
        or ``eosquality run -a``.

    Raises
    ------
    StoreError
        If the store has no such model or version, or the download fails.
    """
    entry = resolve(list_models(), model, version)
    return fetch_entry(entry, output_dir, force=force)[0]
