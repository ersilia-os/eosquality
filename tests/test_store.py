import http.server
import io
import json
import threading
import urllib.parse
import zipfile

import pytest

from eosquality import store
from eosquality.cli import main

LIBRARY = "test_library_v0"
PREFIX = f"eosquality/output/{LIBRARY}/"
PAGE_SIZE = 2
FITTED_WITH = "0.3.2"


def _package(eos_id: str, version: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as package:
        manifest = {
            "eos_id": eos_id,
            "version": version,
            "versions": {"eosquality": FITTED_WITH},
        }
        package.writestr("manifest.json", json.dumps(manifest))
        package.writestr("payload.bin", bytes(200_000))  # larger than the tail read
    return buffer.getvalue()


def _listing(files: dict[str, bytes], prefix: str, token: str | None) -> bytes:
    """An S3 ``ListObjectsV2`` answer, ``PAGE_SIZE`` keys per page."""
    keys = sorted(k for k in files if k.startswith(prefix))
    start = int(token) if token else 0
    page = keys[start : start + PAGE_SIZE]
    more = start + PAGE_SIZE < len(keys)
    contents = "".join(
        f"<Contents><Key>{key}</Key><LastModified>2026-01-0{i + 1}T10:00:00.000Z"
        f"</LastModified><Size>{len(files[key])}</Size></Contents>"
        for i, key in enumerate(page)
    )
    following = (
        f"<NextContinuationToken>{start + PAGE_SIZE}</NextContinuationToken>"
        if more
        else ""
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"{following}{contents}</ListBucketResult>"
    ).encode()


@pytest.fixture
def served(monkeypatch):
    """A local stand-in for the public bucket; yields its ``{key: bytes}`` files."""
    files = {
        PREFIX + "eos0aaa_v1_domain.zip": _package("eos0aaa", "v1"),
        PREFIX + "eos0aaa_v9_domain.zip": _package("eos0aaa", "v9"),
        PREFIX + "eos0aaa_v10_domain.zip": _package("eos0aaa", "v10"),
        PREFIX + "eos0bbb_v2_domain.zip": _package("eos0bbb", "v2"),
        PREFIX + "eos0bbb_v2_domain.log": b"not a model",
        PREFIX + "notes.txt": b"not a model",
        "eosquality/output/other_library/eos0ccc_v1_domain.zip": b"elsewhere",
    }
    truncated: set[str] = set()
    requests: list[int] = []  # the size of each range request

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            url = urllib.parse.urlsplit(self.path)
            query = urllib.parse.parse_qs(url.query)
            key = urllib.parse.unquote(url.path.lstrip("/"))
            if "list-type" in query:
                token = query.get("continuation-token", [None])[0]
                body = _listing(files, query["prefix"][0], token)
            elif key in files:
                body = files[key]
            else:
                self.send_error(404)
                return
            ranged = self.headers.get("Range")
            if ranged:
                first, last = ranged.removeprefix("bytes=").split("-")
                body = body[int(first) : int(last) + 1]
                requests.append(len(body))
            self.send_response(206 if ranged else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[: len(body) // 2] if key in truncated else body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/eosquality/output/"
    monkeypatch.setenv("EOSQUALITY_STORE_BASE_URL", base)
    monkeypatch.setattr(store, "library_dirname", lambda: LIBRARY)
    files_view = {
        "files": files,
        "truncated": truncated,
        "base": base,
        "ranges": requests,
    }
    yield files_view
    server.shutdown()
    server.server_close()


def test_listing_keeps_the_models_of_the_library_in_version_order(served):
    entries = store.list_models()
    assert [(e.eos_id, e.version) for e in entries] == [
        ("eos0aaa", "v1"),
        ("eos0aaa", "v9"),
        ("eos0aaa", "v10"),  # as a number, after v9
        ("eos0bbb", "v2"),
    ]
    first = entries[0]
    assert first.filename == "eos0aaa_v1_domain.zip"
    assert first.url == served["base"] + LIBRARY + "/eos0aaa_v1_domain.zip"
    assert first.size == len(served["files"][PREFIX + first.filename])
    assert first.modified.startswith("2026-01-0")


def test_the_fitting_version_is_read_from_the_manifest_without_a_download(served):
    assert {e.eosquality_version for e in store.list_models()} == {None}
    assert served["ranges"] == []
    entries = store.list_models(manifests=True)
    assert {e.eosquality_version for e in entries} == {FITTED_WITH}
    whole = sum(e.size for e in entries)
    assert 0 < sum(served["ranges"]) < whole / 2


def test_an_unreadable_manifest_is_an_unknown_version(served):
    served["files"][PREFIX + "eos0bbb_v2_domain.zip"] = b"x" * 40
    versions = {
        e.eos_id: e.eosquality_version for e in store.list_models(manifests=True)
    }
    assert versions == {"eos0aaa": FITTED_WITH, "eos0bbb": None}


def test_a_bare_identifier_is_its_highest_version(served):
    entries = store.list_models()
    assert store.resolve(entries, "eos0aaa").version == "v10"
    assert store.resolve(entries, "eos0aaa_v9").version == "v9"
    assert store.resolve(entries, "eos0aaa", "v1").version == "v1"
    assert store.resolve(entries, "eos0aaa_v1_domain.zip").version == "v1"


@pytest.mark.parametrize(
    ("model", "version", "message"),
    [
        ("eos0zzz", None, "no pre-fitted model eos0zzz"),
        ("eos0aaa_v3", None, "no eos0aaa v3; it has v1, v9, v10"),
        ("eos0aaa_v1", "v9", "names v1, but version v9"),
        ("eos0aaa", "9", "invalid version"),
        ("aspirin", None, "not a model name"),
    ],
)
def test_what_the_store_does_not_have_is_a_clear_error(served, model, version, message):
    with pytest.raises(store.StoreError, match=message):
        store.resolve(store.list_models(), model, version)


def test_fetch_writes_the_file_and_keeps_one_already_there(served, tmp_path):
    out = tmp_path / "models"
    path = store.fetch_model("eos0bbb", out)
    assert path == out / "eos0bbb_v2_domain.zip"
    assert path.read_bytes() == served["files"][PREFIX + path.name]
    assert [p.name for p in out.iterdir()] == [path.name]  # no partial file left

    entry = store.resolve(store.list_models(), "eos0bbb")
    assert store.fetch_entry(entry, out) == (path, False)
    assert store.fetch_entry(entry, out, force=True) == (path, True)


def test_another_file_of_that_name_is_not_replaced_without_force(served, tmp_path):
    target = tmp_path / "eos0bbb_v2_domain.zip"
    target.write_bytes(b"mine")
    with pytest.raises(store.StoreError, match="is not the stored file"):
        store.fetch_model("eos0bbb", tmp_path)
    assert target.read_bytes() == b"mine"
    store.fetch_model("eos0bbb", tmp_path, force=True)
    assert zipfile.is_zipfile(target)


def test_an_incomplete_download_leaves_nothing(served, tmp_path):
    served["truncated"].add(PREFIX + "eos0bbb_v2_domain.zip")
    with pytest.raises(store.StoreError):
        store.fetch_model("eos0bbb", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_file_of_another_model_is_rejected(served, tmp_path):
    served["files"][PREFIX + "eos0bbb_v2_domain.zip"] = _package("eos0aaa", "v1")
    with pytest.raises(store.StoreError, match="is of model eos0aaa v1"):
        store.fetch_model("eos0bbb", tmp_path)
    served["files"][PREFIX + "eos0bbb_v2_domain.zip"] = b"x" * 40
    with pytest.raises(store.StoreError, match="not an artifacts file"):
        store.fetch_model("eos0bbb", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_an_unreachable_store_is_a_store_error(monkeypatch):
    monkeypatch.setenv("EOSQUALITY_STORE_BASE_URL", "http://127.0.0.1:9/nothing/")
    with pytest.raises(store.StoreError, match="could not list the store"):
        store.list_models()


def test_the_api_returns_a_table_and_a_path(served, tmp_path):
    import eosquality

    table = eosquality.catalog()
    assert list(table.columns) == [
        "eos_id",
        "version",
        "eosquality_version",
        "size",
        "modified",
        "url",
    ]
    assert set(table["eosquality_version"]) == {FITTED_WITH}
    assert list(table["version"]) == ["v1", "v9", "v10", "v2"]
    assert str(table["modified"].dt.tz) == "UTC"
    path = eosquality.fetch("eos0aaa", tmp_path, version="v9")
    assert path == tmp_path / "eos0aaa_v9_domain.zip"


def _run(argv):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    return exc.value.code


def test_cli_catalog_prints_every_model(served, capsys):
    assert _run(["catalog"]) == 0
    err = capsys.readouterr().err
    assert "eos0aaa" in err and "v10" in err and "eos0bbb" in err
    assert "4 files" in err and "2 models" in err
    assert "eosquality" in err and FITTED_WITH in err


def test_cli_fetch_downloads_the_named_models(served, tmp_path, capsys):
    out = tmp_path / "models"
    assert _run(["fetch", "eos0aaa", "eos0bbb_v2", "-o", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "eos0aaa_v10_domain.zip",
        "eos0bbb_v2_domain.zip",
    ]
    assert _run(["fetch", "eos0aaa", "-o", str(out)]) == 0
    assert "already there" in capsys.readouterr().err


def test_cli_fetch_fails_before_downloading_when_a_name_is_unknown(
    served, tmp_path, capsys
):
    out = tmp_path / "models"
    assert _run(["fetch", "eos0aaa", "eos0zzz", "-o", str(out)]) == 1
    err = " ".join(capsys.readouterr().err.split())
    assert "no pre-fitted model eos0zzz" in err
    assert not out.exists()


def test_the_default_store_url_follows_the_eosvc_layout():
    # `eosvc upload --path output/<library>/<file>` stores it under eosquality/output/
    assert store.DEFAULT_STORE_BASE_URL.endswith("/eosquality/output/")
