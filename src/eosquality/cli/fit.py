"""``eosquality fit`` — fit the reference and/or training scores of one model."""

from __future__ import annotations

import pathlib
import time
from typing import TYPE_CHECKING

import click

from eosquality._registry import (
    ALL_SCORES,
    ALSO_EMITS,
    DEFAULT_MAX_FEATURES,
    REFERENCE_SCORES,
    TRAINING_SCORES,
)
from eosquality.cli._common import (
    CliError,
    jobs_option,
    read_csv,
    require_new_path,
    resolve_model,
    run_command,
    split_values,
    staged_log,
    verbose_option,
)
from eosquality.utils import console
from eosquality.utils.logging import logger

if TYPE_CHECKING:  # heavy imports happen inside the command, not at CLI start-up
    import pandas as pd


def parse_max_features(value: str) -> int | None:
    """The ``--max-features`` value: a positive number, or ``all`` for no cap.

    Parameters
    ----------
    value : str
        The option as typed.

    Returns
    -------
    int or None
        The cap; ``None`` for ``all``.
    """
    if value.strip().lower() == "all":
        return None
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise click.BadParameter("give a positive number or 'all'.")
    return number


def parse_exclude(values: tuple[str, ...]) -> list[str]:
    """Score names from repeated and/or comma-separated ``--exclude`` values.

    Parameters
    ----------
    values : tuple of str
        Raw option values.

    Returns
    -------
    list of str
        Score names, in order, without duplicates.

    Raises
    ------
    CliError
        If a name is not a score.
    """
    names = split_values(values)
    unknown = [n for n in names if n not in ALL_SCORES]
    if unknown:
        raise CliError(
            f"--exclude: unknown score(s) {', '.join(unknown)}; choose from "
            f"{', '.join(ALL_SCORES)}."
        )
    return names


@click.command(
    "fit",
    help=(
        "Fit the quality scores of one model and save them as one artifacts file."
        "\n\nNames must carry the model, e.g. reference_eos4e40_v1.csv and "
        "eos4e40_v1_domain.zip."
    ),
    short_help="Fit quality scores and save artifacts.",
)
@click.option(
    "--reference",
    "-r",
    metavar="CSV",
    help="The model's predictions on the reference library.",
)
@click.option(
    "--training-sets",
    "-t",
    metavar="DIR",
    help="Folder of training sets, one CSV per output column.",
)
@click.option(
    "--artifacts",
    "-a",
    required=True,
    metavar="ZIP",
    help="Artifacts file to write, <eos_id>_<vN>_domain.zip.",
)
@click.option(
    "--exclude",
    multiple=True,
    metavar="SCORES",
    help=("Scores not to fit, comma-separated, e.g. ref_match."),
)
@click.option(
    "--max-features",
    default="all" if DEFAULT_MAX_FEATURES is None else str(DEFAULT_MAX_FEATURES),
    show_default=True,
    metavar="N|all",
    callback=lambda ctx, param, value: parse_max_features(value),
    help=(
        "Most output columns to score; beyond it, one per group of correlated "
        "columns. 'all' sets no limit."
    ),
)
@jobs_option
@verbose_option
def fit(
    reference: str | None,
    training_sets: str | None,
    artifacts: str,
    exclude: tuple[str, ...],
    max_features: int | None,
    jobs: int,
    verbose: bool,
) -> None:
    """Fit the reference and/or training scores and save the artifacts.

    Parameters
    ----------
    reference : str or None
        Reference predictions CSV.
    training_sets : str or None
        Training-sets package.
    artifacts : str
        New artifacts file.
    exclude : tuple of str
        Scores not to fit.
    max_features : int or None
        Cap on the output columns; ``None`` (``all``) for no cap.
    jobs : int
        Worker processes for the descriptors.
    verbose : bool
        Also print debug messages and full tracebacks.
    """
    run_command(
        lambda: _fit(
            reference=reference,
            training_sets=training_sets,
            artifacts=artifacts,
            exclude=exclude,
            max_features=max_features,
            verbose=verbose,
        ),
        verbose=verbose,
        command="fit",
        jobs=jobs,
    )


def _reference(path: str | None) -> pd.DataFrame | None:
    """The reference predictions, when given."""
    if path is None:
        return None
    logger.info(f"fit | reading reference CSV {path}")
    return read_csv(path, "reference CSV")


def _fit(
    *, reference, training_sets, artifacts, exclude, max_features, verbose
) -> None:
    started = time.perf_counter()
    package = pathlib.Path(artifacts)
    if reference is None and training_sets is None:
        raise CliError("give --reference, --training-sets, or both.")
    require_new_path(artifacts, "artifacts file")
    eos_id, version = resolve_model(
        {"--reference": reference, "--training-sets": training_sets}, artifacts
    )
    excluded = parse_exclude(exclude)
    fitted = [
        s
        for s in (REFERENCE_SCORES if reference else ())
        + (TRAINING_SCORES if training_sets else ())
        if s not in excluded
    ]
    console.summary_panel(
        "eosquality · fit",
        [
            ("model", f"{eos_id} {version}"),
            ("reference", console.path(reference) if reference else "—"),
            ("training sets", console.path(training_sets) if training_sets else "—"),
            ("scores", _score_list(fitted)),
            ("artifacts", console.path(package)),
        ],
        icon="◆",
    )
    from eosquality.quality import ErsiliaQuality

    # Next to the artifacts, not inside: the log names this machine's paths.
    with staged_log(package.with_suffix(".log")) as log_path:
        logger.info(f"fit | eosquality {eos_id} {version} → {package}")
        eq = ErsiliaQuality(verbose=verbose).fit(
            _reference(reference),
            training_sets,
            eos_id=eos_id,
            version=version,
            exclude=excluded,
            max_features=max_features,
        )
        with console.section("Save") as section:
            eq.save(package)
            section.summary = console.filesize(package.stat().st_size)
    _fit_summary(eq, package, log_path, started)


def _score_list(names) -> str:
    """Comma-separated score names, with the extra column a score also writes."""
    shown = []
    for name in names:
        shown += [name, *ALSO_EMITS.get(name, ())]
    return ", ".join(shown) or "—"


def _fit_summary(eq, package: pathlib.Path, log_path: pathlib.Path, started) -> None:
    """Final ``✓ Fit complete`` panel."""
    eos_id, version = eq.model_
    console.summary_panel(
        "Fit complete",
        [
            ("model", f"{eos_id} {version}"),
            ("modalities", " + ".join(eq.modalities_)),
            ("scores", _score_list(eq.scores_)),
            (
                "artifacts",
                f"{console.path(package)}  "
                f"[dim]{console.filesize(package.stat().st_size)}[/]",
            ),
            ("log", console.path(log_path)),
            ("time", console.elapsed(time.perf_counter() - started)),
        ],
        color="green",
        icon="✓",
    )
