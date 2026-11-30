"""Defects found in review, each pinned by one test."""

import gc
import pathlib

import pandas as pd
import pytest
from conftest import package_json

from eosquality import ErsiliaQuality


@pytest.mark.parametrize("with_training", [False, True])
def test_invalid_query_smiles_are_reported_with_their_rows(
    reference, library, training_dir, query, capsys, with_training
):
    """Whatever is fitted: before, the warning only came from training-only fits."""
    eq = ErsiliaQuality().fit(
        reference,
        training_dir if with_training else None,
        eos_id="eos0aaa",
        library=library,
    )
    bad = query.head(4).copy()
    bad.loc[bad.index[1], "input"] = "not a smiles"
    bad.loc[bad.index[3], "input"] = None
    scores = eq.run(bad).scores
    warning = "".join(capsys.readouterr().err.split())
    assert "2queryrow(s)haveamissingorunparsableSMILES" in warning
    assert f"({bad['key'].iloc[1]},{bad['key'].iloc[3]})" in warning
    assert scores["ref_match"].isna().tolist() == [False, True, False, True]
    assert scores["ref_typicality_pct"].notna().all()  # output-based: still scored


def test_a_score_taken_from_a_loaded_model_outlives_the_model(
    training_dir, query, tmp_path
):
    """The unpacked files stay for as long as a training score can read them."""
    eq = ErsiliaQuality().fit(training_sets=training_dir, eos_id="eos0aaa")
    expected = eq.training_distance.run(query).score
    eq.save(tmp_path / "eos0aaa_v1_domain.zip")
    loaded = ErsiliaQuality.load(tmp_path / "eos0aaa_v1_domain.zip")
    unpacked = pathlib.Path(loaded._unpacked.name)
    distance = loaded.training_distance
    del loaded
    gc.collect()
    assert unpacked.is_dir()
    pd.testing.assert_series_equal(distance.run(query).score, expected)
    del distance
    gc.collect()
    assert not unpacked.exists()


@pytest.mark.parametrize("with_reference", [False, True])
def test_a_resaved_model_keeps_its_fit_time(
    reference, library, training_dir, tmp_path, with_reference
):
    eq = ErsiliaQuality().fit(
        reference if with_reference else None,
        training_dir,
        eos_id="eos0aaa",
        library=library if with_reference else None,
    )
    eq.save(tmp_path / "first.zip")
    ErsiliaQuality.load(tmp_path / "first.zip").save(tmp_path / "second.zip")
    first = package_json(tmp_path / "first.zip", "manifest.json")
    second = package_json(tmp_path / "second.zip", "manifest.json")
    assert first["fit_timestamp"] and second == first


def test_an_all_digit_key_column_is_not_an_output(reference, library, query):
    """``key`` and ``input`` are metadata whatever their dtype."""
    numeric = reference.assign(key=range(len(reference)))
    eq = ErsiliaQuality().fit(numeric, eos_id="eos0aaa", library=library)
    plain = ErsiliaQuality().fit(reference, eos_id="eos0aaa", library=library)
    assert "key" not in eq.schema_.column_names
    assert eq.schema_.column_names == plain.schema_.column_names
    assert eq.metadata_.n_features == len(eq.schema_.column_names)
    pd.testing.assert_frame_equal(eq.run(query).scores, plain.run(query).scores)


def test_a_download_cut_short_is_refused(library, tmp_path, monkeypatch):
    """A connection that closes early ends the read without an error."""
    import urllib.request

    from eosquality.library import download

    real = urllib.request.urlopen

    class Cut:
        def __init__(self, response):
            self._response = response
            self.headers = response.headers
            self._left = int(response.headers["Content-Length"]) // 2

        def read(self, size):
            chunk = self._response.read(min(size, self._left))
            self._left -= len(chunk)
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._response.close()

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda src, timeout: Cut(real(src, timeout=timeout)),
    )
    with pytest.raises(download.LibraryDownloadError, match="Incomplete download"):
        download.ensure_library_downloaded(
            library.parent.as_uri() + "/",
            library.name,
            tmp_path / "cache",
            "test_library",
        )
    assert not (tmp_path / "cache" / "test_library").exists()


def test_a_damaged_physchem_cache_is_ignored(library, tmp_path):
    """The descriptors are then computed; nothing fails."""
    import shutil

    from eosquality.library.physchem_cache import MATRIX_FILE, PhyschemCache

    copy = shutil.copytree(library, tmp_path / "lib")
    assert PhyschemCache.load(copy) is not None
    matrix = copy / MATRIX_FILE
    matrix.write_bytes(matrix.read_bytes()[:200])
    assert PhyschemCache.load(copy) is None


def test_details_follow_row_position_when_index_labels_repeat(training_dir, query):
    """An index with repeated labels and an unparsable row once mixed rows up."""
    eq = ErsiliaQuality().fit(training_sets=training_dir, eos_id="eos0aaa")
    q = query.head(3)[["key", "input"]].copy()
    q.loc[q.index[1], "input"] = "not a smiles"
    plain = eq.run(q).training_details
    q.index = [0, 0, 1]
    repeated = eq.run(q).training_details
    pd.testing.assert_frame_equal(repeated, plain)
    assert pd.isna(repeated["nn_smiles"].iloc[1])
    assert repeated["nn_smiles"].iloc[[0, 2]].notna().all()


def test_columns_sharing_an_index_keep_their_own_molecules(tmp_path, training_dir):
    """Two columns with the same fingerprints but not the same stereoisomers.

    They share one index. Saved, the second used to get the first one's
    molecule list, so ``trn_in_training`` differed after a save and load.
    """
    folder = tmp_path / "training_eos0aaa_v1"
    folder.mkdir()
    mw = pd.read_csv(training_dir / "mw.csv")
    both = ["C[C@@H](N)C(=O)O", "C[C@H](N)C(=O)O"]  # one fingerprint, two molecules
    pd.concat([mw, pd.DataFrame({"smiles": both})]).to_csv(
        folder / "a.csv", index=False
    )
    eq = ErsiliaQuality().fit(training_sets=folder, eos_id="eos0aaa")
    kept = eq._training.columns["a"].smiles  # the form that represents the pair
    one = [s for s in both if _same(s, kept)]
    other = [s for s in both if not _same(s, kept)]
    assert len(one) == len(other) == 1
    pd.concat([mw, pd.DataFrame({"smiles": one})]).to_csv(folder / "b.csv", index=False)

    eq = ErsiliaQuality().fit(training_sets=folder, eos_id="eos0aaa")
    assert eq._training.indices["a"] is eq._training.indices["b"]  # shared
    eq.save(tmp_path / "eos0aaa_v1_domain.zip")
    loaded = ErsiliaQuality.load(tmp_path / "eos0aaa_v1_domain.zip")
    assert loaded._training.indices["a"] is loaded._training.indices["b"]
    for state in (eq._training, loaded._training):
        assert state.columns["a"].contains(other).all()
        assert not state.columns["b"].contains(other).any()
    query = pd.DataFrame({"key": ["k0", "k1"], "input": [one[0], other[0]]})
    pd.testing.assert_frame_equal(
        loaded.run(query).training_details, eq.run(query).training_details
    )


def _same(smiles: str, standardised: list[str]) -> bool:
    from eosquality.utils.smiles import standardize

    return standardize(smiles) in standardised
