"""Helpers shared by the CLI commands: curated output, log files, failure handling."""

from __future__ import annotations

import os
import pathlib
import shutil
import tempfile
from contextlib import contextmanager
from typing import TYPE_CHECKING

import click

from eosquality import set_verbosity
from eosquality.utils import console, parallel
from eosquality.utils.identifiers import model_from_names, package_stem
from eosquality.utils.logging import logger

if TYPE_CHECKING:  # heavy imports happen inside the commands, not at CLI start-up
    import pandas as pd


class CliError(Exception):
    """A user-facing error: printed as ``✖ error: <message>`` and exit status 1."""


def split_values(values: tuple[str, ...]) -> list[str]:
    """Names from an option given several times and/or as comma-separated lists.

    Parameters
    ----------
    values : tuple of str
        Raw values of a ``multiple=True`` option.

    Returns
    -------
    list of str
        The names, in order, without duplicates or empty entries.
    """
    names = [n.strip() for v in values for n in v.split(",") if n.strip()]
    return list(dict.fromkeys(names))


def require_new_path(path: str, what: str = "output path") -> None:
    """Raise :class:`CliError` if ``path`` already exists.

    Parameters
    ----------
    path : str
        Path that must not exist yet.
    what : str, optional
        How to name the path in the error message.
    """
    if os.path.exists(path):
        raise CliError(
            f"{what} '{path}' already exists; delete or move it before re-running."
        )


def read_csv(path: str, what: str) -> pd.DataFrame:
    """Read a CSV given on the command line.

    Parameters
    ----------
    path : str
        The file.
    what : str
        How to name it in the error message, e.g. ``"query CSV"``.

    Returns
    -------
    pandas.DataFrame

    Raises
    ------
    CliError
        If the file cannot be read, whatever the reason.
    """
    import pandas as pd

    try:
        return pd.read_csv(path)
    except Exception as exc:  # missing, not a CSV, truncated archive, bad encoding…
        raise CliError(f"could not read {what} '{path}': {exc}") from exc


def resolve_model(paths: dict[str, str | None], artifacts: str) -> tuple[str, str]:
    """The model named by a command's paths, which must all agree.

    Parameters
    ----------
    paths : dict of str to (str or None)
        Option (for messages, e.g. ``"--reference"``) → path named
        ``[prefix_]<eos_id>_<version>``; options that were not given are ``None``.
    artifacts : str
        The ``--artifacts`` file, ``[prefix_]<eos_id>_<version>_domain.zip``.

    Returns
    -------
    tuple of (str, str)
        ``(eos_id, version)``.

    Raises
    ------
    CliError
        If a name does not follow its rule or the names disagree.
    """
    named = {option: path for option, path in paths.items() if path is not None}
    try:
        named["--artifacts"] = package_stem(artifacts)
        return model_from_names(named)
    except ValueError as exc:
        raise CliError(str(exc)) from exc


def run_command(fn, *, verbose: bool, command: str, jobs: int | None = None) -> None:
    """Run a command body with curated output; failures become ``✖ error:`` lines.

    Turns the curated console on in the command's accent colour, and restores
    the previous console and verbosity state on exit. With ``verbose``, DEBUG
    logs and full tracebacks also go to the terminal; otherwise tracebacks
    only reach the command's log file (see ``Logger.log_file``).

    Parameters
    ----------
    fn : callable
        Zero-argument function holding the command's work.
    verbose : bool
        Enable DEBUG logging and on-screen tracebacks.
    command : str
        Command name, for its accent colour (``console.STEP_COLORS``).
    jobs : int, optional
        Worker processes for the per-molecule RDKit work (``-1``: every core).
        The CLI is a proper entry point, so it may start a pool (see
        :mod:`eosquality.utils.parallel`).
    """
    # Global output state is restored on exit, so calling the CLI in-process
    # (tests, notebooks) leaves library use silent again.
    previous = (console.enabled(), console.active_color(), logger.verbose, logger.level)
    console.enable(True)
    console.set_active_color(console.STEP_COLORS.get(command, "cyan"))
    if verbose:
        set_verbosity(True)
    ctx = click.get_current_context()
    try:
        with parallel.workers(jobs):
            fn()
    except CliError as exc:
        console.echo(f"[bold red]error:[/] {console.plain(exc)}", "error")
        if verbose and exc.__cause__ is not None:  # the failure behind the message
            console.console.print_exception()
        ctx.exit(1)
    except KeyboardInterrupt:
        console.echo("[bold red]interrupted[/]", "error")
        ctx.exit(130)
    except Exception as exc:  # anything unexpected still exits cleanly with status 1
        console.echo(f"[bold red]error:[/] {console.plain(exc)}", "error")
        if verbose:
            console.console.print_exception()
        ctx.exit(1)
    finally:
        set_verbosity(previous[2])
        logger.set_level(previous[3])
        console.enable(previous[0])
        console.set_active_color(previous[1])


@contextmanager
def staged_log(final_path: pathlib.Path):
    """Log to a temporary file, then append it to ``final_path`` on success.

    For ``fit``, whose artifacts file only exists once saved. On failure
    the temporary log is kept and its path printed.

    Parameters
    ----------
    final_path : pathlib.Path
        Where the log belongs once the command succeeds.

    Yields
    ------
    pathlib.Path
        ``final_path``.
    """
    handle, tmp = tempfile.mkstemp(prefix="eosquality_", suffix=".log")
    os.close(handle)
    ok = False
    try:
        with logger.log_file(tmp):
            yield final_path
        ok = True
    finally:
        if ok and final_path.parent.is_dir():
            with (
                open(final_path, "a", encoding="utf-8") as out,
                open(tmp, encoding="utf-8") as src,
            ):
                shutil.copyfileobj(src, out)
            os.remove(tmp)
        else:
            console.echo(f"[dim]log →[/] {console.path(tmp)}")


def _check_jobs(ctx, param, value: int) -> int:
    """Accept ``-1`` (every core) or a positive worker count."""
    if value == 0:
        raise click.BadParameter("use -1 for every core or a positive number.")
    return value


jobs_option = click.option(
    "--jobs",
    "-j",
    type=click.IntRange(min=-1),
    callback=_check_jobs,
    default=-1,
    show_default=True,
    metavar="N",
    help="Worker processes for the RDKit descriptors (-1: every core, up to 16; 1: none).",
)

verbose_option = click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Show debug messages and tracebacks.",
)
