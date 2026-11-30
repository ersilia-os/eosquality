"""Exceptions raised by eosquality."""


class NotFittedError(RuntimeError):
    """Raised when an ErsiliaQuality method or property needs a fit that was not done."""


class SchemaError(ValueError):
    """Raised when input data does not conform to the expected schema."""


class IncompatibleArtifactsError(ValueError):
    """Raised when saved artifacts were produced against a different reference library.

    The reference library is pinned to the package major version: ``eosquality
    X.y.z`` ships with ``ersilia_reference_library_vX``. Artifacts fit under one
    major cannot be loaded under another — scores would silently differ. Refit
    with a compatible release, or install the release that produced the artifacts.
    """


class ArtifactVersionError(IncompatibleArtifactsError):
    """Raised when a saved artifact was written in an older, unsupported format.

    The artifact's files are present but describe a format this eosquality
    install no longer reads (e.g. an earlier score formula). Refit with the
    current version.
    """


class ArtifactIntegrityError(IncompatibleArtifactsError):
    """Raised when saved artifacts do not match their ``manifest.json``.

    A file is missing, has another size or another checksum than the one
    recorded at fit time: the download, copy or extraction was incomplete, or
    the files were changed afterwards. Fetch the artifacts again, or refit.
    """
