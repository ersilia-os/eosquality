"""Saving and loading :class:`~eosquality.quality.ErsiliaQuality` artifacts."""

from __future__ import annotations

import pathlib
import tempfile
import zipfile
from typing import TYPE_CHECKING, Any

from eosquality._files import (
    file_digest,
    pack_folder,
    read_json,
    unpack_zip,
    write_json,
)
from eosquality._layout import MANIFEST_FILE, REFERENCE_DIR, TRAINING_DIR
from eosquality._registry import SCORE_ORDER
from eosquality.exceptions import (
    ArtifactIntegrityError,
    ArtifactVersionError,
    IncompatibleArtifactsError,
)
from eosquality.library.identity import LIBRARY_ID
from eosquality.scores.extremity import Extremity
from eosquality.scores.reference_match import ReferenceMatch
from eosquality.scores.training_distance import TrainingDistance
from eosquality.scores.training_match import TrainingMatch
from eosquality.scores.training_physchem import TrainingPhyschem
from eosquality.scores.typicality import Typicality
from eosquality.shared.load import load_shared
from eosquality.shared.save import save_shared
from eosquality.shared.state import SharedFitState
from eosquality.training import load_training_state, save_training_state
from eosquality.utils.logging import logger

if TYPE_CHECKING:
    from eosquality.quality import ErsiliaQuality


SCORE_CLASSES = {
    "typicality": Typicality,
    "extremity": Extremity,
    "match": ReferenceMatch,
}
TRAINING_CLASSES = {
    cls.NAME: cls for cls in (TrainingDistance, TrainingPhyschem, TrainingMatch)
}
# Packages whose version is recorded in the manifest. Only RDKit's is
# enforced (by the files that depend on it); the rest document the fit.
_RECORDED_PACKAGES = ("eosquality", "rdkit", "eosframes", "FPSim2", "numpy")


def save(eq, path: str | pathlib.Path) -> pathlib.Path:
    """Write fitted artifacts as one file: a zip of the artifacts folder.

    The files of :func:`save_folder` are written to a temporary folder and
    packed, at the zip's root, into ``path``. The same fit always gives the
    same file, apart from the fit time in its manifest.

    Parameters
    ----------
    eq : ErsiliaQuality
        A fitted orchestrator.
    path : str or pathlib.Path
        Package file to write, by convention ``<eos_id>_<vN>_domain.zip``.

    Returns
    -------
    pathlib.Path
        The package file.

    Raises
    ------
    FileExistsError
        If ``path`` already exists.
    """
    eq._check_fitted()
    target = pathlib.Path(path)
    if target.exists():
        raise FileExistsError(f"{target} already exists; delete it or save elsewhere.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="eosquality_save_") as work:
        pack_folder(save_folder(eq, pathlib.Path(work) / "artifacts"), target)
    logger.info(f"Artifacts saved → {target}")
    return target


def save_folder(eq, path: str | pathlib.Path) -> pathlib.Path:
    """Write fitted artifacts to a folder, one subfolder per modality.

    The unpacked form of a package: :func:`save` zips exactly these files.

    ``reference_mode/`` holds ``shared/`` and each reference score's subfolder;
    ``training_mode/`` holds ``training_sets/`` and each training score's
    subfolder. ``manifest.json`` at the top lists every file with its size
    and SHA-256; :func:`load` checks them.

    Parameters
    ----------
    eq : ErsiliaQuality
        A fitted orchestrator.
    path : str or pathlib.Path
        Artifacts folder (created if needed). It must not already hold
        artifacts: saving over them would mix the old and the new fit.

    Returns
    -------
    pathlib.Path
        The artifacts folder.

    Raises
    ------
    FileExistsError
        If ``path`` already holds a ``reference_mode/`` or ``training_mode/``.
    """
    eq._check_fitted()
    folder = pathlib.Path(path)
    for mode in (REFERENCE_DIR, TRAINING_DIR):
        if (folder / mode).exists():
            raise FileExistsError(
                f"{folder} already holds artifacts ({mode}/); delete it or save "
                "to a new folder."
            )
    folder.mkdir(parents=True, exist_ok=True)
    if eq._shared is not None:
        root = folder / REFERENCE_DIR
        save_shared(eq._shared, root)
        for component in eq._components().values():
            component.save_component(root)
    save_training(eq, folder)
    write_manifest(eq, folder)
    return folder


def save_training(eq, folder: pathlib.Path) -> None:
    """Write ``<folder>/training_mode/`` if the training modality is fitted.

    Parameters
    ----------
    eq : ErsiliaQuality
        The orchestrator.
    folder : pathlib.Path
        Artifacts folder.
    """
    if eq._training is None:
        return
    root = folder / TRAINING_DIR
    save_training_state(eq._training, root)
    for component in eq._training_components().values():
        component.save_component(root)


def write_manifest(eq, folder: pathlib.Path) -> None:
    """Write the top-level ``manifest.json`` summary.

    Parameters
    ----------
    eq : ErsiliaQuality
        The fitted orchestrator.
    folder : pathlib.Path
        Artifacts folder.
    """
    eos_id, version = eq._model_id()
    manifest: dict[str, Any] = {
        "eos_id": eos_id,
        "version": version,
        "modalities": [
            m
            for m, present in (
                ("reference", eq._shared is not None),
                ("training", eq._training is not None),
            )
            if present
        ],
        "scores": list(eq._components()) + list(eq._training_components()),
        "max_features": eq._max_features,  # null: no cap
        "fit_timestamp": _fit_timestamp(eq),
        "versions": _versions(),
    }
    if eq._shared is not None:
        meta = eq._shared.metadata
        manifest["reference"] = {
            "format_version": meta.format_version,
            "n_samples": meta.n_samples,
            "n_features": meta.n_features,
            "n_features_selected": len(eq._shared.selected_columns),
            "library_id": meta.library_id,
        }
    if eq._training is not None:
        from eosquality.training.state import TRAINING_FORMAT_VERSION

        manifest["training"] = {
            "format_version": TRAINING_FORMAT_VERSION,
            "columns": {
                name: {"n": col.n} for name, col in eq._training.columns.items()
            },
        }
    manifest["files"] = file_table(folder)
    write_json(folder / MANIFEST_FILE, manifest)


def file_table(folder: pathlib.Path) -> dict[str, dict[str, Any]]:
    """Size and SHA-256 of every file of the two modality folders.

    Parameters
    ----------
    folder : pathlib.Path
        Artifacts folder.

    Returns
    -------
    dict
        Relative POSIX path → ``{"size", "sha256"}``, sorted by path.
    """
    files = sorted(
        path
        for mode in (REFERENCE_DIR, TRAINING_DIR)
        for path in (folder / mode).rglob("*")
        if path.is_file()
    )
    return {
        path.relative_to(folder).as_posix(): {
            "size": path.stat().st_size,
            "sha256": file_digest(path),
        }
        for path in files
    }


def verify_manifest(folder: pathlib.Path) -> dict[str, Any]:
    """Check an artifacts folder against its ``manifest.json``.

    A partial download or extraction would otherwise load as an artifact
    with fewer scores, or with a damaged table.

    Parameters
    ----------
    folder : pathlib.Path
        Artifacts folder.

    Returns
    -------
    dict
        The manifest.

    Raises
    ------
    ArtifactVersionError
        If the manifest has no file list (written before format 13).
    ArtifactIntegrityError
        If the manifest is missing, or a listed file is missing or differs.
    """
    path = folder / MANIFEST_FILE
    if not path.is_file():
        raise ArtifactIntegrityError(
            f"No {MANIFEST_FILE} in {folder}: the artifacts are incomplete. "
            "Download or copy them again, or refit."
        )
    manifest = read_json(path)
    if "files" not in manifest:
        raise ArtifactVersionError(
            f"Artifacts at {folder} were written by an older eosquality (their "
            f"{MANIFEST_FILE} lists no files). Refit with the current version."
        )
    for relative, expected in manifest["files"].items():
        file = folder / relative
        if not file.is_file():
            problem = "is missing"
        elif file.stat().st_size != expected["size"]:
            problem = f"has {file.stat().st_size} bytes, not {expected['size']}"
        elif file_digest(file) != expected["sha256"]:
            problem = "does not match its checksum"
        else:
            continue
        raise ArtifactIntegrityError(
            f"Artifacts at {folder} are incomplete or corrupted: {relative} "
            f"{problem}. Download or copy them again, or refit."
        )
    return manifest


def _fit_timestamp(eq) -> str:
    """Time of the fit (ISO 8601, UTC): the reference's, else the first training score's."""
    if eq._shared is not None and eq._shared.metadata.fit_timestamp:
        return eq._shared.metadata.fit_timestamp
    for component in eq._training_components().values():
        if component._fit_timestamp:
            return component._fit_timestamp
    return ""


def _versions() -> dict[str, str]:
    """Versions of Python and of the packages a fit depends on."""
    import importlib.metadata as _md
    import platform

    versions = {"python": platform.python_version()}
    for package in _RECORDED_PACKAGES:
        try:
            versions[package] = _md.version(package)
        except _md.PackageNotFoundError:
            versions[package] = "unknown"
    return versions


def load(eq_cls, path: str | pathlib.Path) -> ErsiliaQuality:
    """Reconstruct an orchestrator from a package file written by :func:`save`.

    The package is unpacked into a temporary folder that lives as long as the
    returned instance (the training index is read from it on demand), then
    checked and loaded by :func:`load_folder`.

    Parameters
    ----------
    eq_cls : type
        :class:`ErsiliaQuality` (or a subclass).
    path : str or pathlib.Path
        Package file.

    Returns
    -------
    ErsiliaQuality
        A fitted instance with every score of the package.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ArtifactVersionError
        If ``path`` is a folder (the form written before format 14).
    ArtifactIntegrityError
        If ``path`` is not a readable zip, or its files fail the manifest check.
    """
    source = pathlib.Path(path)
    if not source.exists():
        raise FileNotFoundError(f"No artifacts package found at: {source}")
    if source.is_dir():
        raise ArtifactVersionError(
            f"{source} is a folder; this eosquality install reads artifacts "
            "packaged as one '<eos_id>_<vN>_domain.zip' file. Refit."
        )
    work = tempfile.TemporaryDirectory(prefix="eosquality_load_")
    try:
        try:
            unpack_zip(source, pathlib.Path(work.name))
        except (zipfile.BadZipFile, EOFError, ValueError) as exc:
            raise ArtifactIntegrityError(
                f"{source} is not a readable artifacts package ({exc}). "
                "Download or copy it again, or refit."
            ) from exc
        instance = load_folder(eq_cls, work.name)
    except BaseException:
        work.cleanup()
        raise
    instance._unpacked = work  # removed with the instance
    return instance


def load_folder(eq_cls, path: str | pathlib.Path) -> ErsiliaQuality:
    """Reconstruct an orchestrator from an unpacked artifacts folder.

    Checks every file against ``manifest.json`` first, then loads
    ``reference_mode/`` and/or ``training_mode/``, whichever the fit wrote.

    Parameters
    ----------
    eq_cls : type
        :class:`ErsiliaQuality` (or a subclass).
    path : str or pathlib.Path
        Artifacts folder.

    Returns
    -------
    ErsiliaQuality
        A fitted instance with every component found.
    """
    folder = pathlib.Path(path)
    if not folder.exists():
        raise FileNotFoundError(f"No artifacts folder found at: {folder}")
    if not folder.is_dir():
        raise ValueError(
            f"Expected a directory, got a file: {folder}. "
            "Artifacts are stored as a folder — pass the folder path."
        )
    if (folder / "shared").is_dir() or (folder / "training").is_dir():
        raise ArtifactVersionError(
            f"Artifacts at {folder} use the old flat layout; this eosquality "
            f"install expects {REFERENCE_DIR}/ and {TRAINING_DIR}/ subfolders. Refit."
        )
    has_reference = (folder / REFERENCE_DIR).is_dir()
    has_training = (folder / TRAINING_DIR).is_dir()
    if not has_reference and not has_training:
        raise FileNotFoundError(
            f"No {REFERENCE_DIR}/ or {TRAINING_DIR}/ under {folder} — nothing to load."
        )
    manifest = verify_manifest(folder)
    scores = set(manifest.get("scores", []))
    instance = eq_cls()
    instance._max_features = manifest.get("max_features")
    if has_reference:
        _load_reference(instance, folder / REFERENCE_DIR, scores)
        instance._shared.metadata.fit_timestamp = manifest.get("fit_timestamp", "")
    if has_training:
        _load_training(instance, folder / TRAINING_DIR, scores)
    instance.is_fitted_ = True
    logger.success(
        f"Artifacts loaded from {folder} | modalities={instance.modalities_}"
    )
    return instance


def _load_training(instance, root: pathlib.Path, scores: set[str]) -> None:
    """Fill ``instance`` with the training scores of the manifest, under ``root``."""
    instance._training = load_training_state(root)
    for name, cls in TRAINING_CLASSES.items():
        if name in scores:
            component = cls.load(
                root, shared=instance._shared, training=instance._training
            )
            setattr(instance, name, component)


def _load_reference(instance, root: pathlib.Path, scores: set[str]) -> None:
    """Fill ``instance`` with the reference scores of the manifest, under ``root``."""
    present = [n for n in SCORE_ORDER if n in scores]
    if not present:
        raise FileNotFoundError(f"No reference scores recorded for {root}.")
    shared = load_shared(root)
    check_artifacts_compatibility(shared)
    instance._shared = shared
    for name in present:
        setattr(instance, name, SCORE_CLASSES[name].load(root, shared=shared))


def check_artifacts_compatibility(shared: SharedFitState) -> None:
    """Reject artifacts fit against a different reference library or major.

    Every reference score is calibrated on the library, so every reference
    artifact is checked, whether or not it reads the library at run time.
    Artifacts fit on the canonical library must match this install's
    :data:`LIBRARY_ID`; those fit on a custom library must record its path.
    The package major version must also match.

    Parameters
    ----------
    shared : SharedFitState
        Loaded shared state of the reference modality.
    """
    import importlib.metadata as _md

    from packaging.version import InvalidVersion, Version

    library_id = shared.metadata.library_id
    if library_id != LIBRARY_ID and not shared.metadata.library_path:
        raise IncompatibleArtifactsError(
            f"Artifacts were fit against reference library {library_id!r} but "
            f"this install ships {LIBRARY_ID!r}. Install a compatible "
            "eosquality release or refit against the current library."
        )
    saved = shared.metadata.eosquality_version
    try:
        current = _md.version("eosquality")
    except _md.PackageNotFoundError:  # running from a source tree
        return
    if saved == "unknown":  # fitted from a source tree
        return
    try:
        saved_major = Version(saved).major
        current_major = Version(current).major
    except InvalidVersion as exc:
        raise IncompatibleArtifactsError(
            f"Artifacts record an unreadable eosquality version ({saved!r}). Refit."
        ) from exc
    if saved_major != current_major:
        raise IncompatibleArtifactsError(
            f"Artifacts were fit with eosquality {shared.metadata.eosquality_version} "
            f"(major={saved_major}) but this install is {current} "
            f"(major={current_major}). Install a matching eosquality release or refit."
        )
