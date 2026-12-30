"""Read an Ersilia Model Hub model's training data record for a pre-fit.

A helper of ``fetch_training`` in ``scripts/_fetch.sh``, in two steps::

    python scripts/_training_record.py record <eos_id> <vN> <record.json>
    python scripts/_training_record.py copy <record.json> <training_data> <out>

A model keeps its training data record, ``training_data.json``, in its git
repository at ``model/framework/fit/training_data/``, and the data files the
record names in its eosvc storage, under ``training_data/data/``. Each entry of
``endpoints`` names an output column (``name``) and, when that output was
trained on data of its own, its file (``file``, relative to
``training_data/``) and the file's ``sha256``.

``record`` reads the record from GitHub and checks it, before anything is
downloaded. ``copy`` checks each downloaded file against its ``sha256`` and
writes one ``<output column>.csv`` per output, the folder ``eosquality fit -t``
reads.

eosvc keeps only the current data, and a record always describes the current
weights. So the record is read at the model's default branch, and the
``Release`` in the model's metadata there must have the major version being
fitted. ``TRAINING_REF`` reads the record at another branch, tag or commit,
such as ``refs/pull/<n>/head`` for a record in review, without that check; the
``sha256`` of each file still ties it to the stored data.
``EOSQUALITY_MODEL_REPOS_URL`` replaces
``https://raw.githubusercontent.com/ersilia-os`` (for tests).

Exit status: 0 on success; 1 with an ``error:`` line on stderr; 3 from
``record`` when the default branch has no record, which means the model has
not moved to this layout yet and ``fetch_training`` reads the old one.
Progress goes to stderr; nothing is written on stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import urllib.error
import urllib.parse
from collections import Counter
from collections.abc import Iterable
from typing import NamedTuple

from eosquality.utils.remote import RemoteError, open_url

RAW_BASE_URL = "https://raw.githubusercontent.com/ersilia-os"
RECORD_PATH = "model/framework/fit/training_data/training_data.json"
# Model repositories have one or the other; both carry `Release`.
METADATA_FILES = ("metadata.yml", "metadata.json")
DEFAULT_REF = "HEAD"
NO_RECORD = 3

# The endpoint statuses of an output trained on labels of its own. `derived`
# and `auxiliary` outputs (a transform, an uncertainty, a domain score) may
# name the file of the output they come from, but have no labels of their own.
# They are left out, as the old layout left them out, so a refit keeps the
# same columns.
TRAINED_STATUSES = ("extracted", "renamed", "shared_fit")

_MODEL_RE = re.compile(r"eos[0-9][A-Za-z0-9]{3}")
_VERSION_RE = re.compile(r"v([0-9]+)")
_RELEASE_RE = re.compile(r"v?([0-9]+)(?:\.[0-9]+)*")
_YAML_RELEASE_RE = re.compile(r"""^Release:\s*["']?([^"'\s]+)""", re.MULTILINE)
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class RecordError(Exception):
    """A record that cannot be read or used; the message says why."""


class TrainingSet(NamedTuple):
    """The data file of one output column, as the record names it."""

    name: str
    file: pathlib.PurePosixPath
    sha256: str


def _say(message: str) -> None:
    print(message, file=sys.stderr)


def _raw_url(model: str, ref: str, path: str) -> str:
    base = os.environ.get("EOSQUALITY_MODEL_REPOS_URL", RAW_BASE_URL).rstrip("/")
    return f"{base}/{model}/{urllib.parse.quote(ref, safe='/')}/{path}"


def _get(url: str) -> bytes | None:
    """The body at ``url``, or ``None`` when the server answers 404."""
    try:
        with open_url(url) as response:
            return response.read()
    except RemoteError as exc:
        # Only a 404 means "not there": any other failure must stop the build,
        # never send it to the old layout.
        cause = exc.__cause__
        if isinstance(cause, urllib.error.HTTPError) and cause.code == 404:
            return None
        raise RecordError(str(exc)) from exc


def read_record(model: str, ref: str) -> dict | None:
    """The model's training data record at ``ref``.

    Parameters
    ----------
    model : str
        The model identifier, which is also its repository name.
    ref : str
        A branch, tag, commit or ``HEAD`` (the default branch).

    Returns
    -------
    dict or None
        The record, or ``None`` when the repository has none at ``ref`` (or is
        private: GitHub answers 404 to anonymous reads of either).

    Raises
    ------
    RecordError
        If it cannot be read, or is not a JSON object.
    """
    body = _get(_raw_url(model, ref, RECORD_PATH))
    if body is None:
        return None
    try:
        record = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RecordError(
            f"the training data record of {model} at {ref} is not valid JSON: {exc}"
        ) from exc
    if not isinstance(record, dict):
        raise RecordError(
            f"the training data record of {model} at {ref} is not a JSON object"
        )
    return record


def _release(model: str, ref: str) -> str | None:
    """The ``Release`` in the model's metadata at ``ref``, such as ``v1.2.0``."""
    for name in METADATA_FILES:
        body = _get(_raw_url(model, ref, name))
        if body is None:
            continue
        text = body.decode("utf-8", errors="replace")
        if name.endswith(".json"):
            try:
                release = json.loads(text).get("Release")
            except (json.JSONDecodeError, AttributeError):
                release = None
        else:
            match = _YAML_RELEASE_RE.search(text)
            release = match.group(1) if match else None
        return str(release) if release else None
    return None


def _check_version(
    model: str, version: str, release: str | None, has_record: bool
) -> None:
    """Stop unless the default branch is at the major version being fitted."""
    match = _RELEASE_RE.fullmatch(release.strip()) if release else None
    if match is None:
        found = f"a Release of {release!r}" if release else "no Release"
        _say(
            f"warning: {model} has {found} in its metadata at {DEFAULT_REF}; the "
            f"version of its training sets is not checked"
        )
        return
    major = int(match.group(1))
    if major != int(version[1:]):
        way_out = (
            f"set TRAINING_REF={DEFAULT_REF} to use the current record for "
            f"{version} anyway"
            if has_record
            else "give its training sets with TRAINING_DIR=<folder>"
        )
        raise RecordError(
            f"{model} is at release {release} on its default branch, not "
            f"{version}. eosvc keeps only the current training data, so it may "
            f"not be the data {version} was trained on. Fit v{major}, or "
            f"{way_out}"
        )


def _counts(values: Iterable[object]) -> str:
    """``"derived 3, auxiliary 1"``: how often each value occurs, most first."""
    return ", ".join(f"{value} {n}" for value, n in Counter(values).most_common())


def _why_none(record: dict) -> str:
    """Why a record gives no training set, in words."""
    endpoints = record.get("endpoints") or []
    libraries = record.get("libraries") or []
    if endpoints:
        why = (
            f"none of its {len(endpoints)} outputs has a training set of its own "
            f"({_counts(e.get('status') for e in endpoints)})"
        )
    else:
        why = "it lists no outputs"
    if libraries:
        why += (
            f"; its libraries ({_counts(lib.get('status') for lib in libraries)}) "
            "are datasets of the whole model, which eosquality does not use as the "
            "training set of an output"
        )
    return f"{why} (record status {record.get('status')}, task {record.get('task')})"


def _is_trained(endpoint: dict) -> bool:
    return endpoint.get("status") in TRAINED_STATUSES and bool(endpoint.get("file"))


def _column_name(endpoint: dict) -> str:
    """The endpoint's output column, checked to be usable as a file name."""
    name = endpoint.get("name")
    if not isinstance(name, str) or not name or name[0] == "." or "/" in name:
        raise RecordError(f"output name {name!r} in the record is not a file name")
    return name


def _data_file(endpoint: dict) -> pathlib.PurePosixPath:
    """The endpoint's ``file``, checked to be a path under ``data/``."""
    # Only data/ is downloaded, and nothing may point out of the stage folder.
    path = pathlib.PurePosixPath(str(endpoint["file"]))
    if path.is_absolute() or ".." in path.parts or path.parts[:1] != ("data",):
        raise RecordError(
            f"the file of output {endpoint.get('name')!r}, {str(path)!r}, is not "
            "under data/"
        )
    return path


def training_sets(record: dict) -> list[TrainingSet]:
    """The outputs of a record that get a training set, in record order.

    Parameters
    ----------
    record : dict
        A training data record.

    Returns
    -------
    list of TrainingSet
        One per endpoint with a status in ``TRAINED_STATUSES`` and a file.
        Outputs that share a file each have an entry.

    Raises
    ------
    RecordError
        If the model is confidential, no output has a training set, or an
        output's name, file or ``sha256`` cannot be used.
    """
    model = record.get("eos_id")
    # The store is public: a confidential model is refused even if a record
    # ever named files.
    if record.get("status") == "confidential":
        raise RecordError(
            f"{model} is confidential: its training data may not go into the "
            "public store"
        )
    sets: list[TrainingSet] = []
    seen: set[str] = set()
    for endpoint in record.get("endpoints") or []:
        if not _is_trained(endpoint):
            continue
        name, file = _column_name(endpoint), _data_file(endpoint)
        # Case-insensitive: on macOS two such names would be one file.
        if name.lower() in seen:
            raise RecordError(f"output {name!r} is listed twice in the record")
        seen.add(name.lower())
        sha256 = endpoint.get("sha256")
        # Without it nothing ties the record to the unversioned eosvc files.
        if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
            raise RecordError(
                f"the record gives {file}, the training set of {name!r}, no valid "
                "sha256 (64 lowercase hex digits), so the stored file cannot be "
                "checked"
            )
        sets.append(TrainingSet(name, file, sha256))
    if not sets:
        raise RecordError(
            f"no training sets for {model} in its record: {_why_none(record)}. "
            "TRAINING_DIR=<folder> fits from a local folder of <output column>.csv "
            "files instead"
        )
    return sets


def fetch_record(model: str, version: str, ref: str | None) -> dict | None:
    """Read the record a pre-fit of ``model`` ``version`` uses, and check it.

    Parameters
    ----------
    model : str
        The model identifier.
    version : str
        The version being fitted, ``v<major>``.
    ref : str or None
        The git ref to read the record at (``TRAINING_REF``); ``None`` reads
        it at the default branch and checks the model's version there.

    Returns
    -------
    dict or None
        The record; ``None`` when ``ref`` is ``None`` and the default branch
        has no record (the model is still in the old layout).

    Raises
    ------
    RecordError
        If the record cannot be read or used, or the default branch is at
        another major version.
    """
    chosen = ref is not None
    ref = ref or DEFAULT_REF
    record = read_record(model, ref)
    if record is None and chosen:
        raise RecordError(
            f"no training data record for {model} at {ref} (TRAINING_REF): "
            f"{_raw_url(model, ref, RECORD_PATH)} was not found"
        )
    release = _release(model, ref)
    if not chosen:
        # Also before the old layout, which holds the current data too.
        _check_version(model, version, release, has_record=record is not None)
    if record is None:
        return None
    sets = training_sets(record)
    endpoints = record.get("endpoints") or []
    left_out = [e.get("status") for e in endpoints if not _is_trained(e)]
    n_libraries = len(record.get("libraries") or [])
    _say(
        f"training data record of {model} at {ref}"
        + (f" (release {release})" if release else "")
        + f": {len(sets)} of {len(endpoints)} outputs have a training set"
        + (f" (left out: {_counts(left_out)})" if left_out else "")
        + (f"; libraries not used: {n_libraries}" if n_libraries else "")
    )
    return record


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_training_sets(
    record: dict, training_data: pathlib.Path, out: pathlib.Path
) -> int:
    """Write one ``<output column>.csv`` per trained output into ``out``.

    Every file is checked before any is written.

    Parameters
    ----------
    record : dict
        The model's training data record.
    training_data : pathlib.Path
        The downloaded ``training_data/`` folder (with ``data/`` inside).
    out : pathlib.Path
        The folder to write, created if needed.

    Returns
    -------
    int
        The number of files written.

    Raises
    ------
    RecordError
        If the record cannot be used (see :func:`training_sets`), or a file is
        missing or does not match its ``sha256``.
    """
    sets = training_sets(record)
    digests: dict[pathlib.PurePosixPath, str] = {}
    for item in sets:
        source = training_data / item.file
        if not source.is_file():
            raise RecordError(
                f"{item.file}, the training set of {item.name!r}, is not in the "
                "model's eosvc storage"
            )
        if item.file not in digests:  # outputs that share a file hash it once
            digests[item.file] = _sha256(source)
        if digests[item.file] != item.sha256:
            raise RecordError(
                f"{item.file} in the model's eosvc storage is not the file its "
                f"record describes: its sha256 is {digests[item.file]}, the record "
                f"says {item.sha256}"
            )
    out.mkdir(parents=True, exist_ok=True)
    for item in sets:
        shutil.copyfile(training_data / item.file, out / f"{item.name}.csv")
    return len(sets)


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    record = steps.add_parser("record", help="read and check the record")
    record.add_argument("model")
    record.add_argument("version")
    record.add_argument("output", type=pathlib.Path, help="where to save the record")
    copy = steps.add_parser("copy", help="write one <output column>.csv per output")
    copy.add_argument("record", type=pathlib.Path)
    copy.add_argument("training_data", type=pathlib.Path)
    copy.add_argument("output", type=pathlib.Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run one step; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        The arguments; ``sys.argv[1:]`` by default.

    Returns
    -------
    int
        The exit status: 0, 1 (error) or ``NO_RECORD``.
    """
    args = _parse(argv)
    try:
        if args.step == "record":
            if not _MODEL_RE.fullmatch(args.model):
                raise RecordError(f"invalid model id {args.model!r}")
            if not _VERSION_RE.fullmatch(args.version):
                raise RecordError(f"invalid version {args.version!r} (expected v<N>)")
            ref = os.environ.get("TRAINING_REF") or None
            record = fetch_record(args.model, args.version, ref)
            if record is None:
                _say(
                    f"no training data record for {args.model} at {DEFAULT_REF}; "
                    "reading the old layout"
                )
                return NO_RECORD
            args.output.write_text(json.dumps(record))
        else:
            record = json.loads(args.record.read_text())
            n = copy_training_sets(record, args.training_data, args.output)
            _say(f"training sets of {record.get('eos_id')}: {n} column file(s)")
    except RecordError as exc:
        _say(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
