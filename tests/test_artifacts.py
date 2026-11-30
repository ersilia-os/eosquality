"""The saved artifacts package: one file, complete, checked, movable, reproducible."""

import json
import shutil
import zipfile

import pandas as pd
import pytest
from conftest import edit_package, package_json, package_members

from eosquality import ErsiliaQuality, _layout
from eosquality.exceptions import ArtifactIntegrityError, ArtifactVersionError


def _fit(reference, library, training_dir):
    return ErsiliaQuality().fit(
        reference, training_dir, eos_id="eos0aaa", library=library, max_features=4
    )


@pytest.fixture(scope="module")
def saved(reference, library, training_dir, tmp_path_factory):
    """The package of a fit with both modalities, and the fitted orchestrator."""
    package = tmp_path_factory.mktemp("saved") / "eos0aaa_v1_domain.zip"
    eq = _fit(reference, library, training_dir)
    eq.save(package)
    return eq, package


def _copy(package, tmp_path):
    """A copy of the package under another path, free to be damaged."""
    (tmp_path / "elsewhere").mkdir(parents=True)
    return shutil.copy(package, tmp_path / "elsewhere" / package.name)


def test_the_package_is_one_plain_zip_with_the_files_at_its_root(saved):
    _, package = saved
    assert package.is_file() and zipfile.is_zipfile(package)
    assert list(package.parent.iterdir()) == [package]  # nothing left next to it
    members = package_members(package)
    assert _layout.MANIFEST_FILE in members
    assert {m.split("/")[0] for m in members} == {
        _layout.MANIFEST_FILE,
        _layout.REFERENCE_DIR,
        _layout.TRAINING_DIR,
    }


def test_manifest_lists_every_file_the_versions_and_the_settings(saved):
    _, package = saved
    manifest = package_json(package, _layout.MANIFEST_FILE)
    assert set(manifest["files"]) == set(package_members(package)) - {
        _layout.MANIFEST_FILE
    }
    assert {"python", "eosquality", "rdkit", "eosframes", "FPSim2", "numpy"} == set(
        manifest["versions"]
    )
    assert manifest["fit_timestamp"] and manifest["max_features"] == 4


def test_the_package_holds_only_what_a_run_reads(saved):
    """No log, no fit-only kNN table, no per-score timestamps, no local path."""
    _, package = saved
    members = package_members(package)
    names = {m.rsplit("/", 1)[-1] for m in members}
    assert _layout.INDEX_KNN_FILE not in names
    assert not [n for n in names if n.endswith(".log")]
    assert names.isdisjoint({"smiles.csv", "all_smiles.txt", "arrays.npz"})
    with zipfile.ZipFile(package) as archive:
        text = "".join(archive.read(m).decode() for m in members if m.endswith(".json"))
    assert str(package.parent) not in text and "fit_duration" not in text


def test_a_moved_package_gives_the_same_scores(saved, query, tmp_path):
    eq, package = saved
    moved = _copy(package, tmp_path)
    pd.testing.assert_frame_equal(
        ErsiliaQuality.load(moved).run(query).scores, eq.run(query).scores
    )


def test_a_loaded_package_leaves_nothing_behind(saved, query):
    """The temporary unpacked folder goes away with the instance."""
    import gc
    import pathlib

    _, package = saved
    eq = ErsiliaQuality.load(package)
    eq.run(query)
    unpacked = pathlib.Path(eq._unpacked.name)
    assert unpacked.is_dir()
    del eq
    gc.collect()
    assert not unpacked.exists()


def test_a_missing_score_folder_is_refused_not_skipped(saved, tmp_path):
    _, package = saved
    broken = _copy(package, tmp_path)
    edit_package(
        broken,
        lambda folder: shutil.rmtree(folder / "reference_mode" / "extremity"),
        sign=False,
    )
    with pytest.raises(ArtifactIntegrityError, match="is missing"):
        ErsiliaQuality.load(broken)


def test_a_truncated_or_altered_file_is_refused(saved, tmp_path):
    _, package = saved
    table = f"reference_mode/typicality/{_layout.SELF_AGGREGATES_FILE}"

    def shorten(folder):
        (folder / table).write_bytes((folder / table).read_bytes()[:-8])

    def flip(folder):  # same size
        content = (folder / table).read_bytes()
        (folder / table).write_bytes(content[:-1] + bytes([content[-1] ^ 1]))

    for damage, message in ((shorten, "bytes"), (flip, "checksum")):
        broken = _copy(package, tmp_path / message)
        edit_package(broken, damage, sign=False)
        with pytest.raises(ArtifactIntegrityError, match=message):
            ErsiliaQuality.load(broken)
    cut = _copy(package, tmp_path / "cut")  # a download that stopped half way
    with open(cut, "r+b") as f:
        f.truncate(package.stat().st_size // 2)
    with pytest.raises(ArtifactIntegrityError, match="not a readable artifacts"):
        ErsiliaQuality.load(cut)


def test_a_package_without_a_file_list_is_refused(saved, tmp_path):
    _, package = saved

    def no_list(folder):
        manifest = folder / _layout.MANIFEST_FILE
        listed = json.loads(manifest.read_text())
        del listed["files"]
        manifest.write_text(json.dumps(listed))

    broken = _copy(package, tmp_path / "a")
    edit_package(broken, no_list, sign=False)
    with pytest.raises(ArtifactVersionError, match="older eosquality"):
        ErsiliaQuality.load(broken)
    broken = _copy(package, tmp_path / "b")
    edit_package(
        broken, lambda folder: (folder / _layout.MANIFEST_FILE).unlink(), sign=False
    )
    with pytest.raises(ArtifactIntegrityError, match="manifest.json"):
        ErsiliaQuality.load(broken)


def test_the_same_fit_gives_the_same_files(
    saved, reference, library, training_dir, tmp_path
):
    """Nothing but the manifest's timestamp depends on when or where it was fitted."""
    _, package = saved
    again = tmp_path / "again" / package.name
    _fit(reference, library, training_dir).save(again)
    first = package_json(package, _layout.MANIFEST_FILE)["files"]
    second = package_json(again, _layout.MANIFEST_FILE)["files"]
    assert set(first) == set(second)
    # FPSim2 writes the index; HDF5 may stamp it.
    different = {name for name in first if first[name] != second[name]}
    assert {n for n in different if not n.endswith(_layout.INDEX_FILE)} == set()
