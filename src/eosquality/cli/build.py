"""``eosquality build`` — prepare a reference-library folder from a SMILES CSV.

Release / maintenance tool. End users do not normally call this; the
canonical reference library ships with each release. Used to prepare a
replacement library for the next release, or a non-canonical library for
internal testing (point ``EOSQUALITY_REFERENCE_LIBRARY_PATH`` at the result,
or pass it as ``library=`` to ``ErsiliaQuality.fit``).

The folder holds the library SMILES, a ``metadata.json`` with its identity, the
connectivity keys that ``ref_match`` / ``ref_scaffold`` look up, and the raw
physchem descriptors of its molecules (a cache for the training scores).
"""

import pathlib
import time

import click

from eosquality.cli._common import (
    CliError,
    jobs_option,
    read_csv,
    require_new_path,
    run_command,
    verbose_option,
)
from eosquality.library.build import build_library
from eosquality.utils import console
from eosquality.utils.versions import package_version


@click.command(
    "build",
    help=("Build a reference-library folder from a SMILES CSV (maintainers)."),
    short_help="Build a reference-library folder from a SMILES CSV.",
)
@click.option(
    "--input",
    "-i",
    "input_path",
    required=True,
    metavar="PATH",
    help="Reference library CSV file (must have a 'smiles' column).",
)
@click.option(
    "--output", "-o", required=True, metavar="PATH", help="Output library folder."
)
@click.option(
    "--name",
    default=None,
    metavar="NAME",
    help=(
        "Library identity (library_name). Default: the CSV file name without its "
        "extension, which must then be a library id such as "
        "ersilia_reference_library_v1."
    ),
)
@click.option(
    "--max-samples",
    default=None,
    type=click.IntRange(min=1),
    metavar="N",
    help="Truncate input to the first N molecules (for testing).",
)
@jobs_option
@verbose_option
def build(
    input_path: str,
    output: str,
    name: str | None,
    max_samples: int | None,
    jobs: int,
    verbose: bool,
) -> None:
    """Build the library folder: SMILES, metadata, connectivity keys, physchem cache.

    Parameters
    ----------
    input_path : str
        Library CSV with a ``smiles`` column.
    output : str
        Output folder; it must not exist yet.
    name : str or None
        Library identity; defaults to the CSV file stem, which must be a
        library id (``ersilia_reference_library_vN``).
    max_samples : int or None
        Optional truncation for testing.
    jobs : int
        Worker processes for the standardisation and the connectivity keys.
    verbose : bool
        Print debug messages.
    """
    run_command(
        lambda: _build(input_path, output, name, max_samples),
        verbose=verbose,
        command="build",
        jobs=jobs,
    )


def _read_library(input_path: str, max_samples: int | None) -> list[str]:
    """SMILES of the library CSV, optionally truncated."""
    df = read_csv(input_path, "library file")
    if "smiles" not in df.columns:
        raise CliError(
            f"library CSV must contain a 'smiles' column (found: {list(df.columns)})"
        )
    smiles = list(df["smiles"])
    return smiles[:max_samples] if max_samples else smiles


def _library_name(input_path: str, name: str | None) -> str:
    """The library identity: ``--name``, else the CSV stem, which must be a library id."""
    from eosquality.library.identity import is_library_id

    if name:
        return name
    stem = pathlib.Path(input_path).stem
    if not is_library_id(stem):
        raise CliError(
            f"the library name '{stem}' (from the CSV file name) is not a library "
            "id like 'ersilia_reference_library_v1'; rename the file or pass --name."
        )
    return stem


def _build(
    input_path: str, output: str, name: str | None, max_samples: int | None
) -> None:
    """Body of ``eosquality build`` (see :func:`build`)."""
    require_new_path(output, "library folder")
    library_name = _library_name(input_path, name)
    smiles = _read_library(input_path, max_samples)
    started = time.perf_counter()
    console.summary_panel(
        "eosquality · build",
        [
            (
                "library",
                f"{console.path(input_path)}  [dim]{len(smiles):,} molecules[/]",
            ),
            ("name", library_name),
            ("output", console.path(output)),
        ],
        icon="◆",
    )
    steps = console.Steps(1)
    with console.section("Build") as section:
        try:
            with steps("Connectivity keys and physchem descriptors") as st:
                build_library(smiles, output, library_name)
                st.summary = f"{len(smiles):,} molecules"
        except Exception as exc:
            raise CliError(f"library build failed: {exc}") from exc
        section.summary = console.folder_size(output)
    console.summary_panel(
        "Build complete",
        [
            ("library", console.path(output)),
            ("time", console.elapsed(time.perf_counter() - started)),
        ],
        color="green",
        icon="✓",
    )
