"""``eosquality catalog`` — list the pre-fitted models in the public store."""

import click

from eosquality.cli._common import CliError, run_command, verbose_option
from eosquality.library.identity import library_dirname
from eosquality.utils import console


@click.command(
    "catalog",
    help=(
        "List the pre-fitted Ersilia Model Hub models in the public store, for "
        "the reference library of this release, with the eosquality version "
        "each was fitted with. Download one with 'eosquality "
        "fetch'. Uses the network. Honours EOSQUALITY_STORE_BASE_URL."
    ),
    short_help="List the pre-fitted models available in the store.",
)
@verbose_option
def catalog(verbose: bool) -> None:
    """Print the table of stored models.

    Parameters
    ----------
    verbose : bool
        Print debug messages.
    """

    def _work():
        from eosquality.store import StoreError, list_models, store_base_url

        console.summary_panel(
            "eosquality · catalog",
            [
                ("library", library_dirname()),
                ("source", console.plain(store_base_url())),
            ],
            icon="◆",
        )
        try:
            entries = list_models(manifests=True)
        except StoreError as exc:
            raise CliError(str(exc)) from exc
        if not entries:
            console.echo(
                "the store has no pre-fitted model for this library", "warning"
            )
            return
        console.table(
            ["model", "version", "eosquality", "size", "uploaded"],
            [
                (
                    e.eos_id,
                    e.version,
                    e.eosquality_version or "?",
                    console.filesize(e.size),
                    e.modified[:10],
                )
                for e in entries
            ],
            max_rows=None,
        )
        models = len({e.eos_id for e in entries})
        console.echo(
            f"{console.plural(len(entries), 'file')} · "
            f"{console.plural(models, 'model')} · "
            "download with [bold]eosquality fetch <model>[/]",
            "success",
        )

    run_command(_work, verbose=verbose, command="catalog")
