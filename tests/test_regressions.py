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
