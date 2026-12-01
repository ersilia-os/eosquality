"""``eosquality fetch`` — download pre-fitted models from the public store."""

import time

import click

from eosquality.cli._common import CliError, run_command, verbose_option
from eosquality.library.identity import library_dirname
from eosquality.utils import console


@click.command(
    "fetch",
    help=(
        "Download the artifacts file of one or more pre-fitted models, "
        "<eos_id>_<vN>_domain.zip, ready for 'eosquality run -a'. MODEL is an "
        "identifier (eos4e40: its highest version in the store) or an "
        "identifier with its version (eos4e40_v1). 'eosquality catalog' lists "
        "what the store has. Uses the network. Honours EOSQUALITY_STORE_BASE_URL."
    ),
    short_help="Download pre-fitted models from the store.",
)
@click.argument("models", nargs=-1, required=True, metavar="MODEL...")
@click.option(
    "--output",
    "-o",
    type=click.Path(file_okay=False),
    default=".",
    show_default=True,
    help="Folder to write the files into (created if missing).",
)
@click.option(
    "--force",
    "-f",
    is_flag=True,
    help="Download again, replacing a file already there.",
)
@verbose_option
def fetch(models: tuple[str, ...], output: str, force: bool, verbose: bool) -> None:
    """Download the named models' artifacts files into a folder.

    Parameters
    ----------
    models : tuple of str
        Model names: ``eos4e40`` or ``eos4e40_v1``.
    output : str
        Folder to write into.
    force : bool
        Download again even if the file is already there.
    verbose : bool
        Print debug messages.
    """

    def _work():
        from eosquality.store import (
            StoreError,
            fetch_entry,
            list_models,
            resolve,
            store_base_url,
        )

        started = time.perf_counter()
        console.summary_panel(
            "eosquality · fetch",
            [
                ("library", library_dirname()),
                ("source", console.plain(store_base_url())),
                ("folder", console.path(output)),
            ],
            icon="◆",
        )
        try:
            entries = list_models()
            # Every name is resolved before any download: a typo fails at once.
            wanted = list(dict.fromkeys(resolve(entries, name) for name in models))
            fetched = 0
            for entry in wanted:
                path, downloaded = fetch_entry(entry, output, force=force)
                fetched += downloaded
                note = console.filesize(entry.size) if downloaded else "already there"
                console.echo(f"{entry.filename} · {note}", "success")
        except StoreError as exc:
            raise CliError(str(exc)) from exc
        console.summary_panel(
            "Fetch complete",
            [
                ("files", f"{len(wanted)} ({fetched} downloaded)"),
                ("folder", console.path(output)),
                ("size", console.filesize(sum(e.size for e in wanted))),
                ("time", console.elapsed(time.perf_counter() - started)),
                ("next", f"eosquality run -i QUERY.csv -a {path.name} -o OUT.csv"),
            ],
            color="green",
            icon="✓",
        )

    run_command(_work, verbose=verbose, command="fetch")
