"""Read public files over plain HTTPS: the one place that opens a URL.

Used by ``eosquality setup`` (the reference library) and by the store of
pre-fitted models (``catalog`` and ``fetch``). The files are public objects, so
the standard library is enough: no eosvc, no AWS client, no credentials.
"""

from __future__ import annotations

import pathlib
import urllib.error
import urllib.request

from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from eosquality.utils import console

_CHUNK_BYTES = 256 * 1024
# Per-socket-operation timeout; a stalled connection fails instead of hanging.
_TIMEOUT_SECONDS = 60


class RemoteError(RuntimeError):
    """Raised when a remote file cannot be read, or is read incompletely."""


def download_progress() -> Progress:
    """A not-yet-started progress display for file downloads.

    It draws nothing while the curated output is off, so library calls stay
    silent.

    Returns
    -------
    rich.progress.Progress
        Use as a context manager and pass to :func:`download_file`.
    """
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.fields[filename]}[/]"),
        BarColumn(bar_width=None),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console.console,
        transient=True,
        disable=not console.enabled(),
    )


def open_url(src: str, *, error: type[RemoteError] = RemoteError, hint: str = ""):
    """Open ``src`` for reading.

    Parameters
    ----------
    src : str
        URL.
    error : type, optional
        Exception class to raise, a :class:`RemoteError`.
    hint : str, optional
        What the user can do instead, added to a network error.

    Returns
    -------
    http.client.HTTPResponse
        The open response; the caller closes it.

    Raises
    ------
    RemoteError
        On an HTTP error status or a network failure.
    """
    try:
        return urllib.request.urlopen(src, timeout=_TIMEOUT_SECONDS)
    except urllib.error.HTTPError as exc:
        raise error(f"HTTP {exc.code} fetching {src}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise error(
            f"Network error fetching {src}: {exc.reason}. Check your connection"
            + (f", or {hint}" if hint else "")
            + "."
        ) from exc


def read_text(src: str) -> str:
    """The body of ``src`` as text.

    Parameters
    ----------
    src : str
        URL.

    Returns
    -------
    str
        The decoded body (UTF-8).

    Raises
    ------
    RemoteError
        If the URL cannot be read.
    """
    with open_url(src) as response:
        return response.read().decode("utf-8")


def read_range(src: str, start: int, length: int) -> bytes:
    """``length`` bytes of ``src`` from byte ``start`` (an HTTP range request).

    Parameters
    ----------
    src : str
        URL.
    start : int
        Offset of the first byte.
    length : int
        Number of bytes.

    Returns
    -------
    bytes

    Raises
    ------
    RemoteError
        If the URL cannot be read, or the server ignores the range.
    """
    if length <= 0:
        return b""
    request = urllib.request.Request(
        src, headers={"Range": f"bytes={start}-{start + length - 1}"}
    )
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
            if response.status != 206:
                raise RemoteError(f"{src} does not serve byte ranges")
            return response.read()
    except urllib.error.HTTPError as exc:
        raise RemoteError(f"HTTP {exc.code} fetching {src}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RemoteError(f"Network error fetching {src}: {exc.reason}.") from exc


def download_file(
    src: str,
    dst: pathlib.Path,
    progress: Progress | None = None,
    *,
    error: type[RemoteError] = RemoteError,
    hint: str = "",
) -> int:
    """Stream one file to ``dst``.

    Parameters
    ----------
    src : str
        URL.
    dst : pathlib.Path
        File to write.
    progress : rich.progress.Progress, optional
        A started display (:func:`download_progress`) to report into.
    error : type, optional
        Exception class to raise, a :class:`RemoteError`.
    hint : str, optional
        What the user can do instead, added to a network error.

    Returns
    -------
    int
        The bytes written.

    Raises
    ------
    RemoteError
        If the file cannot be read, or the connection closed before its end.
    """
    response = open_url(src, error=error, hint=hint)
    length = response.headers.get("Content-Length")
    expected = int(length) if length and length.isdigit() else None
    task = None
    if progress is not None:
        task = progress.add_task("download", total=expected, filename=dst.name)
    written = 0
    with response, open(dst, "wb") as out:
        while chunk := response.read(_CHUNK_BYTES):
            out.write(chunk)
            written += len(chunk)
            if task is not None:
                progress.update(task, advance=len(chunk))
    # A connection closed early ends the read loop without an error.
    if expected is not None and written != expected:
        raise error(
            f"Incomplete download of {src}: {written:,} of {expected:,} bytes. "
            "Run the command again."
        )
    return written
