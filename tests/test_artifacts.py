"""The saved artifacts folder: complete, checked, movable and reproducible."""

import json
import shutil

import pandas as pd
import pytest

from eosquality import ErsiliaQuality, _layout
from eosquality._files import file_digest
from eosquality.exceptions import ArtifactIntegrityError, ArtifactVersionError


@pytest.fixture(scope="module")
def saved(reference, library, training_dir, tmp_path_factory):
    """Artifacts of a fit with both modalities, and the fitted orchestrator."""
    folder = tmp_path_factory.mktemp("saved") / "eos0aaa_v1"
    eq = ErsiliaQuality().fit(
        reference, training_dir, eos_id="eos0aaa", library=library, max_features=4
    )
    eq.save(folder)
    return eq, folder


def _copy(folder, tmp_path):
    """A copy of the artifacts under another path, free to be damaged."""
    return shutil.copytree(folder, tmp_path / "elsewhere" / folder.name)


def _files(folder) -> set[str]:
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}


def test_manifest_lists_every_file_and_the_versions(saved):
    _, folder = saved
    manifest = json.loads((folder / _layout.MANIFEST_FILE).read_text())
    assert set(manifest["files"]) == _files(folder) - {_layout.MANIFEST_FILE}
    assert {"python", "eosquality", "rdkit", "eosframes", "FPSim2", "numpy"} == set(
        manifest["versions"]
    )
    assert manifest["fit_timestamp"]


def test_artifacts_hold_only_what_a_run_reads(saved):
    """No log, no fit-only kNN table, no per-score timestamps, no absolute path."""
    _, folder = saved
    names = {name.rsplit("/", 1)[-1] for name in _files(folder)}
    assert _layout.INDEX_KNN_FILE not in names
    assert not [n for n in names if n.endswith(".log")]
    for score in ("typicality", "extremity", "match"):
        assert not (folder / "reference_mode" / score / "metadata.json").exists()
    text = "".join(
        p.read_text() for p in folder.rglob("*") if p.suffix in {".json", ".txt"}
    )
    assert str(folder.parent) not in text and "fit_duration" not in text


def test_a_moved_folder_gives_the_same_scores(saved, query, tmp_path):
    eq, folder = saved
    moved = _copy(folder, tmp_path)
    pd.testing.assert_frame_equal(
        ErsiliaQuality.load(moved).run(query).scores, eq.run(query).scores
    )


def test_a_missing_score_folder_is_refused_not_skipped(saved, tmp_path):
    _, folder = saved
    broken = _copy(folder, tmp_path)
    shutil.rmtree(broken / "reference_mode" / "extremity")
    with pytest.raises(ArtifactIntegrityError, match="is missing"):
        ErsiliaQuality.load(broken)


def test_a_truncated_or_altered_file_is_refused(saved, tmp_path):
    _, folder = saved
    broken = _copy(folder, tmp_path)
    table = broken / "reference_mode/typicality" / _layout.SELF_AGGREGATES_FILE
    content = table.read_bytes()
    table.write_bytes(content[:-8])
    with pytest.raises(ArtifactIntegrityError, match="bytes"):
        ErsiliaQuality.load(broken)
    table.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))  # same size
    with pytest.raises(ArtifactIntegrityError, match="checksum"):
        ErsiliaQuality.load(broken)


def test_a_folder_without_a_file_list_is_refused(saved, tmp_path):
    _, folder = saved
    broken = _copy(folder, tmp_path)
    manifest = broken / _layout.MANIFEST_FILE
    listed = json.loads(manifest.read_text())
    del listed["files"]
    manifest.write_text(json.dumps(listed))
    with pytest.raises(ArtifactVersionError, match="older eosquality"):
        ErsiliaQuality.load(broken)
    manifest.unlink()
    with pytest.raises(ArtifactIntegrityError, match="manifest.json"):
        ErsiliaQuality.load(broken)


def test_the_same_fit_gives_the_same_files(
    saved, reference, library, training_dir, tmp_path
):
    """Nothing but the manifest's timestamp depends on when or where it was fitted."""
    _, folder = saved
    again = tmp_path / "again" / folder.name
    ErsiliaQuality().fit(
        reference, training_dir, eos_id="eos0aaa", library=library, max_features=4
    ).save(again)
    assert _files(again) == _files(folder)
    different = {
        name
        for name in _files(folder) - {_layout.MANIFEST_FILE}
        if file_digest(folder / name) != file_digest(again / name)
    }
    # FPSim2 writes the index; HDF5 may stamp it.
    assert {n for n in different if not n.endswith(_layout.INDEX_FILE)} == set()
