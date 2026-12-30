"""The training sets of a Hub model, read from its training data record.

``scripts/_training_record.py`` reads the record from a local stand-in for
GitHub, and ``fetch_training`` (``scripts/_fetch.sh``) runs with a stand-in
for ``eosvc``: nothing is downloaded.
"""

import hashlib
import http.server
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading

import pandas as pd
import pytest

SCRIPTS = pathlib.Path(__file__).parent.parent / "scripts"
FIXTURES = pathlib.Path(__file__).parent / "fixtures"
MODEL = "eos0aaa"
RECORD = "model/framework/fit/training_data/training_data.json"
TRAINING_DATA = "model/framework/fit/training_data"

FAKE_EOSVC = """#!/usr/bin/env bash
# Stand-in for `eosvc download --path P`: copies $FAKE_EOSVC/<repo>/P here.
[[ "$1" == download && "$2" == --path ]] || exit 2
src="$FAKE_EOSVC/$EVC_REPO_NAME/$3"
[[ -e "$src" ]] || { echo "Nothing found at $3" >&2; exit 1; }
mkdir -p "$(dirname "$3")"
cp -r "$src" "$3"
"""


@pytest.fixture(scope="module")
def tr():
    spec = importlib.util.spec_from_file_location(
        "_training_record", SCRIPTS / "_training_record.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def github(monkeypatch):
    """A local stand-in for raw.githubusercontent.com: ``{path: bytes}``."""
    files: dict[str, bytes] = {}
    failing: set[str] = set()
    asked: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.lstrip("/")
            asked.append(path)
            if path in failing:
                self.send_error(500)
            elif path in files:
                self.send_response(200)
                self.send_header("Content-Length", str(len(files[path])))
                self.end_headers()
                self.wfile.write(files[path])
            else:
                self.send_error(404)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv(
        "EOSQUALITY_MODEL_REPOS_URL", f"http://127.0.0.1:{server.server_address[1]}"
    )
    monkeypatch.delenv("TRAINING_REF", raising=False)
    yield {"files": files, "failing": failing, "asked": asked}
    server.shutdown()
    server.server_close()


def _csv(smiles: list[str], values: list[float]) -> bytes:
    return (
        pd.DataFrame({"smiles": smiles, "value": values}).to_csv(index=False).encode()
    )


@pytest.fixture(scope="module")
def data_files() -> dict[str, bytes]:
    """Two data files in the new format (``smiles``, ``value``)."""
    smiles = pd.read_csv(FIXTURES / "smiles_700.csv")["smiles"].tolist()
    return {
        "data/activity.csv": _csv(smiles[:30], [i % 2 for i in range(30)]),
        "data/panel.csv": _csv(smiles[30:60], [float(i) for i in range(30)]),
    }


def _sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _record(data_files: dict[str, bytes]) -> dict:
    activity, panel = data_files["data/activity.csv"], data_files["data/panel.csv"]
    return {
        "eos_id": MODEL,
        "task": "Annotation",
        "status": "extracted",
        "endpoints": [
            {
                "name": "activity",
                "status": "extracted",
                "file": "data/activity.csv",
                "sha256": _sha(activity),
            },
            {
                "name": "panel_a",
                "status": "shared_fit",
                "file": "data/panel.csv",
                "sha256": _sha(panel),
            },
            {
                "name": "panel_b",
                "status": "renamed",
                "file": "data/panel.csv",
                "sha256": _sha(panel),
            },
            {
                "name": "activity_std",
                "status": "auxiliary",
                "file": "data/activity.csv",
                "sha256": _sha(activity),
            },
            {"name": "weight", "status": "no_training_set", "reason_code": "formula"},
        ],
        "libraries": [{"name": "chembl", "status": "pointer"}],
    }


def _publish(github, record: dict | None, release: str | None = "v1.2.0", ref="HEAD"):
    if record is not None:
        github["files"][f"{MODEL}/{ref}/{RECORD}"] = json.dumps(record).encode()
    if release is not None:
        metadata = f"Identifier: {MODEL}\nRelease: {release}\n".encode()
        github["files"][f"{MODEL}/{ref}/metadata.yml"] = metadata


def _storage(root: pathlib.Path, files: dict[str, bytes]) -> pathlib.Path:
    """A model's ``training_data/`` folder as eosvc would download it."""
    folder = root / TRAINING_DATA
    for name, body in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(body)
    return folder


def _record_step(tr, tmp_path, version="v1") -> tuple[int, pathlib.Path]:
    saved = tmp_path / "record.json"
    return tr.main(["record", MODEL, version, str(saved)]), saved


# --- record -------------------------------------------------------------------


def test_record_and_copy_give_one_file_per_trained_output(
    tr, github, data_files, tmp_path, capsys
):
    _publish(github, _record(data_files))
    status, saved = _record_step(tr, tmp_path)
    assert status == 0
    err = capsys.readouterr().err
    assert "at HEAD (release v1.2.0): 3 of 5 outputs have a training set" in err
    assert "(left out: auxiliary 1, no_training_set 1); libraries not used: 1" in err

    storage = _storage(tmp_path / "eosvc", data_files)
    out = tmp_path / "training"
    assert tr.main(["copy", str(saved), str(storage), str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "activity.csv",
        "panel_a.csv",
        "panel_b.csv",
    ]
    assert (out / "panel_b.csv").read_bytes() == data_files["data/panel.csv"]
    assert "training sets of eos0aaa: 3 column file(s)" in capsys.readouterr().err


def test_the_copied_files_are_read_as_training_sets(tr, github, data_files, tmp_path):
    from eosquality.training.data import load_training

    _publish(github, _record(data_files))
    _, saved = _record_step(tr, tmp_path)
    out = tmp_path / "training"
    tr.main(["copy", str(saved), str(_storage(tmp_path, data_files)), str(out)])
    columns = load_training(out, ["activity", "panel_a", "panel_b", "weight"])
    assert list(columns) == ["activity", "panel_a", "panel_b"]
    assert columns["panel_a"].signature == columns["panel_b"].signature


def test_no_record_on_the_default_branch_means_the_old_layout(
    tr, github, tmp_path, capsys
):
    _publish(github, None)
    status, saved = _record_step(tr, tmp_path)
    assert status == tr.NO_RECORD == 3
    assert not saved.exists()
    assert "reading the old layout" in capsys.readouterr().err


def test_the_old_layout_of_another_major_version_is_refused(
    tr, github, tmp_path, capsys
):
    _publish(github, None, release="v2.0.0")
    status, _ = _record_step(tr, tmp_path, version="v1")
    assert status == 1
    err = capsys.readouterr().err
    assert "eos0aaa is at release v2.0.0 on its default branch, not v1" in err
    assert "Fit v2, or give its training sets with TRAINING_DIR=<folder>" in err


def test_a_server_error_is_not_taken_for_a_missing_record(tr, github, tmp_path, capsys):
    github["failing"].add(f"{MODEL}/HEAD/{RECORD}")
    status, _ = _record_step(tr, tmp_path)
    assert status == 1
    assert "error: HTTP 500" in capsys.readouterr().err


def test_a_record_of_another_major_version_is_refused(
    tr, github, data_files, tmp_path, capsys
):
    _publish(github, _record(data_files), release="v2.0.0")
    status, _ = _record_step(tr, tmp_path, version="v1")
    assert status == 1
    err = capsys.readouterr().err
    assert "eos0aaa is at release v2.0.0 on its default branch, not v1" in err
    assert "Fit v2, or set TRAINING_REF=HEAD to use the current record" in err


def test_training_ref_reads_the_record_there_without_the_version_check(
    tr, github, data_files, tmp_path, monkeypatch, capsys
):
    ref = "refs/pull/7/head"
    _publish(github, _record(data_files), release="v2.0.0", ref=ref)
    monkeypatch.setenv("TRAINING_REF", ref)
    status, saved = _record_step(tr, tmp_path, version="v1")
    assert status == 0 and saved.exists()
    assert f"at {ref} (release v2.0.0)" in capsys.readouterr().err
    assert all(path.startswith(f"{MODEL}/{ref}/") for path in github["asked"])


def test_a_chosen_ref_without_a_record_is_an_error(
    tr, github, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("TRAINING_REF", "v1.0.0")
    status, _ = _record_step(tr, tmp_path)
    assert status == 1
    assert "no training data record for eos0aaa at v1.0.0" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("name", "body", "seen"),
    [
        ("metadata.json", b'{"Identifier": "eos0aaa", "Release": "v1.1.1"}', "v1.1.1"),
        ("metadata.yml", b"Release: '1.0.0'\n", "1.0.0"),
    ],
)
def test_the_release_is_read_from_either_metadata_file(
    tr, github, data_files, tmp_path, capsys, name, body, seen
):
    _publish(github, _record(data_files), release=None)
    github["files"][f"{MODEL}/HEAD/{name}"] = body
    status, _ = _record_step(tr, tmp_path)
    assert status == 0
    assert f"(release {seen})" in capsys.readouterr().err


def test_a_model_without_a_release_is_not_checked(
    tr, github, data_files, tmp_path, capsys
):
    _publish(github, _record(data_files), release=None)
    status, _ = _record_step(tr, tmp_path)
    assert status == 0
    assert "has no Release in its metadata at HEAD" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("record", "said"),
    [
        (
            {
                "task": "Representation",
                "status": "extracted",
                "endpoints": [],
                "libraries": [
                    {"name": "corpus", "status": "stored", "file": "data/c.csv"},
                    {"name": "chembl", "status": "pointer"},
                ],
            },
            "it lists no outputs; its libraries (stored 1, pointer 1) are datasets "
            "of the whole model",
        ),
        (
            {
                "task": "Annotation",
                "status": "no_training_set",
                "endpoints": [
                    {"name": "a", "status": "no_training_set"},
                    {"name": "b", "status": "no_training_set"},
                    {"name": "c", "status": "derived", "file": "data/a.csv"},
                ],
            },
            "none of its 3 outputs has a training set of its own "
            "(no_training_set 2, derived 1)",
        ),
    ],
    ids=["libraries-only", "no-trained-output"],
)
def test_a_record_without_training_sets_says_why(
    tr, github, tmp_path, capsys, record, said
):
    _publish(github, {"eos_id": MODEL, **record})
    status, _ = _record_step(tr, tmp_path)
    assert status == 1
    err = capsys.readouterr().err
    assert said in err
    assert "TRAINING_DIR=<folder>" in err


def test_a_confidential_model_is_refused_before_any_download(
    tr, github, data_files, tmp_path, capsys
):
    # Even a confidential record that named files: the store is public.
    _publish(github, {**_record(data_files), "status": "confidential"})
    status, saved = _record_step(tr, tmp_path)
    assert status == 1 and not saved.exists()
    assert "eos0aaa is confidential" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"sha256": None}, "no valid sha256"),
        ({"sha256": "ABC"}, "no valid sha256"),
        ({"name": "../escape"}, "is not a file name"),
        ({"name": "PANEL_A"}, "listed twice"),
        ({"file": "../../secret.csv"}, "is not under data/"),
        ({"file": "activity.csv"}, "is not under data/"),
    ],
    ids=["no-sha256", "bad-sha256", "name", "duplicate", "escape", "not-data"],
)
def test_an_unusable_entry_is_refused_before_any_download(
    tr, github, data_files, tmp_path, capsys, change, said
):
    record = _record(data_files)
    record["endpoints"][0].update(change)
    record["endpoints"][0] = {k: v for k, v in record["endpoints"][0].items() if v}
    _publish(github, record)
    status, saved = _record_step(tr, tmp_path)
    assert status == 1 and not saved.exists()
    assert said in capsys.readouterr().err


# --- copy ---------------------------------------------------------------------


def _copy(tr, record: dict, storage: pathlib.Path, tmp_path) -> int:
    saved = tmp_path / "record.json"
    saved.write_text(json.dumps(record))
    return tr.main(["copy", str(saved), str(storage), str(tmp_path / "training")])


def test_a_file_that_does_not_match_its_sha256_is_refused(
    tr, data_files, tmp_path, capsys
):
    changed = {**data_files, "data/panel.csv": data_files["data/panel.csv"] + b"x,1\n"}
    storage = _storage(tmp_path / "eosvc", changed)
    assert _copy(tr, _record(data_files), storage, tmp_path) == 1
    err = capsys.readouterr().err
    assert "data/panel.csv in the model's eosvc storage is not the file" in err
    assert not (tmp_path / "training").exists()  # checked before any copy


def test_a_missing_data_file_is_refused(tr, data_files, tmp_path, capsys):
    only = {"data/activity.csv": data_files["data/activity.csv"]}
    storage = _storage(tmp_path / "eosvc", only)
    assert _copy(tr, _record(data_files), storage, tmp_path) == 1
    err = capsys.readouterr().err
    assert "data/panel.csv, the training set of 'panel_a', is not in" in err


# --- fetch_training (scripts/_fetch.sh) ---------------------------------------


@pytest.fixture
def fetch_training(tmp_path, github):
    """Runs ``fetch_training`` with a stand-in eosvc over ``<tmp>/eosvc``."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "eosvc").write_text(FAKE_EOSVC)
    (bin_dir / "eosvc").chmod(0o755)
    storage = tmp_path / "eosvc"
    env = {
        **os.environ,
        "FAKE_EOSVC": str(storage),
        # `python` must be the interpreter running the tests (it has eosquality).
        "PATH": os.pathsep.join(
            [str(bin_dir), str(pathlib.Path(sys.executable).parent), os.environ["PATH"]]
        ),
    }

    def run(out: pathlib.Path) -> subprocess.CompletedProcess:
        script = f'source "{SCRIPTS / "_fetch.sh"}"; fetch_training {MODEL} v1 "{out}"'
        return subprocess.run(
            ["bash", "-c", script], env=env, capture_output=True, text=True
        )

    return run, storage / MODEL


needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


@needs_bash
def test_fetch_training_reads_the_record_and_the_data_folder(
    fetch_training, github, data_files, tmp_path
):
    run, storage = fetch_training
    _publish(github, _record(data_files))
    _storage(storage, {**data_files, "activity.csv": b"old layout file"})
    result = run(tmp_path / "training")
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    names = sorted(p.name for p in (tmp_path / "training").iterdir())
    assert names == ["activity.csv", "panel_a.csv", "panel_b.csv"]
    assert (tmp_path / "training" / "activity.csv").read_bytes() == data_files[
        "data/activity.csv"
    ]


@needs_bash
def test_fetch_training_falls_back_to_the_old_layout(fetch_training, github, tmp_path):
    run, storage = fetch_training
    _publish(github, None)
    old = {"activity.csv": b"smiles\nCCO\n", "manifest.csv": b"", "coverage.csv": b""}
    _storage(storage, {**old, "data/activity.csv": b"smiles,value\nCCO,1\n"})
    result = run(tmp_path / "training")
    assert result.returncode == 0, result.stderr
    # The sidecars and data/ are not column files.
    assert [p.name for p in (tmp_path / "training").iterdir()] == ["activity.csv"]
    assert (tmp_path / "training" / "activity.csv").read_bytes() == old["activity.csv"]
    assert "1 column file(s) (old layout)" in result.stderr


@needs_bash
def test_fetch_training_does_not_fall_back_when_the_record_cannot_be_read(
    fetch_training, github, tmp_path
):
    run, storage = fetch_training
    github["failing"].add(f"{MODEL}/HEAD/{RECORD}")
    _storage(storage, {"activity.csv": b"smiles\nCCO\n"})
    result = run(tmp_path / "training")
    assert result.returncode == 1
    assert "error: HTTP 500" in result.stderr
    assert not (tmp_path / "training").exists()


@needs_bash
def test_fetch_training_stops_when_the_data_files_are_not_stored(
    fetch_training, github, data_files, tmp_path
):
    run, storage = fetch_training
    _publish(github, _record(data_files))
    _storage(storage, {"activity.csv": b"old layout file"})  # no data/ folder
    result = run(tmp_path / "training")
    assert result.returncode == 1
    assert f"nothing at {TRAINING_DATA}/data in its eosvc storage" in result.stderr
    assert not (tmp_path / "training").exists()
