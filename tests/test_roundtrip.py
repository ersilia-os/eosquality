import json

import numpy as np
import pandas as pd
import pytest
from conftest import edit_package, package_members

from eosquality import ErsiliaQuality, Typicality, _artifacts
from eosquality.exceptions import (
    ArtifactVersionError,
    IncompatibleArtifactsError,
    NotFittedError,
    SchemaError,
)

REFERENCE = ["typicality", "extremity", "match"]
PCT_SCORES = ("typicality", "extremity")


@pytest.fixture(scope="module")
def fitted(reference, library):
    return ErsiliaQuality().fit(
        reference, eos_id="eos0aaa", library=library, max_features=4
    )


def test_run_columns_and_ranges(fitted, query):
    scores = fitted.run(query).scores
    assert list(scores.columns) == [
        "ref_typicality_pct",
        "ref_typicality_raw",
        "ref_extremity_pct",
        "ref_extremity_raw",
        "ref_match",
        "ref_scaffold",
    ]
    calibrated = scores[[f"ref_{n}_pct" for n in PCT_SCORES]]
    finite = calibrated.to_numpy()[np.isfinite(calibrated.to_numpy())]
    assert (finite > 0).all() and (finite <= 1).all()
    raw = scores["ref_extremity_raw"].dropna()
    assert ((raw >= 0) & (raw <= 1)).all()
    assert set(scores["ref_match"].dropna()) <= {0, 1}


def test_save_load_roundtrip(fitted, query, tmp_path):
    before = fitted.run(query)
    fitted.save(tmp_path / "art")
    loaded = ErsiliaQuality.load(tmp_path / "art")
    after = loaded.run(query)
    pd.testing.assert_frame_equal(before.scores, after.scores)
    assert before.metadata.keys() == after.metadata.keys()


def test_artifacts_hold_no_splits_or_scaled_reference(fitted, tmp_path):
    fitted.save(tmp_path / "art")
    members = package_members(tmp_path / "art")
    assert "reference_mode/shared/schema.json" in members
    for gone in ("shared/splits.json", "shared/reference_repr.npy", "knn/"):
        assert not [m for m in members if f"reference_mode/{gone}" in m]


def test_standalone_component_load(fitted, query, tmp_path):
    _artifacts.save_folder(fitted, tmp_path / "art")
    expected = fitted.run(query).scores
    typicality = Typicality.load(tmp_path / "art/reference_mode").run(query)
    np.testing.assert_array_equal(
        typicality.score.to_numpy(), expected["ref_typicality_pct"].to_numpy()
    )


def test_old_format_is_rejected(fitted, tmp_path):
    fitted.save(tmp_path / "art")

    def drop_version(folder):
        meta_path = folder / "reference_mode/shared/metadata.json"
        meta = json.loads(meta_path.read_text())
        del meta["format_version"]
        meta_path.write_text(json.dumps(meta))

    edit_package(tmp_path / "art", drop_version)
    with pytest.raises(ArtifactVersionError):
        ErsiliaQuality.load(tmp_path / "art")


def test_refit_replaces_all_components(reference, library):
    exclude = lambda keep: [f"ref_{n}" for n in REFERENCE if n not in keep]  # noqa: E731
    eq = ErsiliaQuality().fit(
        reference,
        eos_id="eos0aaa",
        library=library,
        exclude=exclude(["typicality", "match"]),
    )
    eq.fit(reference, eos_id="eos0aaa", library=library, exclude=exclude(["extremity"]))
    assert eq.typicality is None and eq.match is None and eq.extremity is not None


def test_output_scores_run_without_smiles(reference, library, query):
    eq = ErsiliaQuality().fit(
        reference, eos_id="eos0aaa", library=library, exclude=["ref_match"]
    )
    assert list(eq.run(query.drop(columns=["input"])).scores.columns) == [
        "ref_typicality_pct",
        "ref_typicality_raw",
        "ref_extremity_pct",
        "ref_extremity_raw",
    ]


def test_reference_must_match_the_library(reference, library):
    with pytest.raises(ValueError, match="SMILES"):
        ErsiliaQuality().fit(reference.iloc[::-1], eos_id="eos0aaa", library=library)


def test_excluding_everything_is_an_error(reference, library):
    with pytest.raises(ValueError, match="nothing to fit"):
        ErsiliaQuality().fit(
            reference,
            eos_id="eos0aaa",
            library=library,
            exclude=[f"ref_{n}" for n in REFERENCE],
        )
    with pytest.raises(ValueError, match="Unknown score"):
        ErsiliaQuality().fit(
            reference, eos_id="eos0aaa", library=library, exclude=["support"]
        )


def test_old_flat_layout_is_rejected(fitted, tmp_path):
    fitted.save(tmp_path / "art")
    edit_package(
        tmp_path / "art",
        lambda folder: (folder / "reference_mode").rename(folder / "shared"),
        sign=False,
    )
    with pytest.raises(ArtifactVersionError, match="old flat layout"):
        ErsiliaQuality.load(tmp_path / "art")
    (tmp_path / "folder").mkdir()  # the form written before format 14
    with pytest.raises(ArtifactVersionError, match="is a folder"):
        ErsiliaQuality.load(tmp_path / "folder")


def test_metadata_keys_are_stable(fitted, query):
    """The public metadata contract (docs/api.md)."""
    metadata = fitted.run(query).metadata
    assert metadata["n_reference"] == 600
    for score in PCT_SCORES:
        assert metadata[f"ref_{score}_anchor"] == pytest.approx(0.5, abs=0.02)
    assert metadata["ref_match_n_molecules"] > 0
    assert metadata["ref_match_n_scaffolds"] > 0
    # No key repeats its own score name, and none is left unprefixed.
    assert metadata["columns"] == fitted.columns_
    for key in metadata:
        if key in ("n_reference", "columns"):
            continue
        assert key.startswith(("ref_", "trn_")), key
        score = "_".join(key.split("_")[:2])
        assert not key[len(score) + 1 :].startswith(score.split("_")[1]), key


def test_saving_over_existing_artifacts_is_refused(fitted, tmp_path):
    fitted.save(tmp_path / "art")
    with pytest.raises(FileExistsError, match="already exists"):
        fitted.save(tmp_path / "art")


def test_loading_something_that_is_not_artifacts_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="No artifacts package"):
        ErsiliaQuality.load(tmp_path / "nope")
    (tmp_path / "file.txt").write_text("x")
    with pytest.raises(IncompatibleArtifactsError, match="not a readable artifacts"):
        ErsiliaQuality.load(tmp_path / "file.txt")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="nothing to load"):
        _artifacts.load_folder(ErsiliaQuality, tmp_path / "empty")


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ({"library_id": "another_library", "library_path": ""}, "another_library"),
        ({"eosquality_version": "9.9.9"}, "major=9"),
    ],
)
def test_artifacts_of_another_library_or_major_are_refused(
    fitted, tmp_path, edit, message
):
    fitted.save(tmp_path / "art")

    def change(folder):
        meta_path = folder / "reference_mode/shared/metadata.json"
        meta = json.loads(meta_path.read_text())
        meta_path.write_text(json.dumps({**meta, **edit}))

    edit_package(tmp_path / "art", change)
    with pytest.raises(IncompatibleArtifactsError, match=message):
        ErsiliaQuality.load(tmp_path / "art")


def test_an_unfitted_instance_refuses_to_run(query):
    eq = ErsiliaQuality()
    with pytest.raises(NotFittedError, match="not fitted"):
        eq.run(query)
    with pytest.raises(NotFittedError):
        _ = eq.reference_typicality_


def test_an_anchor_needs_its_score_to_be_fitted(reference, library):
    eq = ErsiliaQuality().fit(
        reference, eos_id="eos0aaa", library=library, exclude=["ref_typicality"]
    )
    with pytest.raises(RuntimeError, match="only defined when typicality"):
        _ = eq.reference_typicality_
    assert eq.reference_extremity_ == pytest.approx(0.5, abs=0.02)


def test_a_query_without_smiles_is_refused_when_ref_match_is_fitted(fitted, query):
    with pytest.raises(SchemaError, match="'input' \\(or 'smiles'\\) column"):
        fitted.run(query.drop(columns=["input"]))


def test_smiles_is_accepted_as_the_input_column(fitted, query):
    renamed = query.rename(columns={"input": "smiles"})
    pd.testing.assert_frame_equal(fitted.run(renamed).scores, fitted.run(query).scores)


def test_artifacts_without_ref_match_do_not_need_the_library_to_run(
    reference, library, query, tmp_path
):
    """Only ref_match reads the library at run time."""
    import shutil

    copy = tmp_path / "lib"
    shutil.copytree(library, copy)
    eq = ErsiliaQuality().fit(
        reference, eos_id="eos0aaa", library=copy, exclude=["ref_match"]
    )
    eq.save(tmp_path / "art")
    shutil.rmtree(copy)  # the custom library is gone
    scores = ErsiliaQuality.load(tmp_path / "art").run(query).scores
    assert list(scores.columns)[0] == "ref_typicality_pct" and len(scores) == len(query)


def test_model_and_scores_are_public_and_survive_a_save(fitted, tmp_path):
    assert fitted.model_ == ("eos0aaa", "v1")
    assert fitted.scores_ == ["ref_typicality", "ref_extremity", "ref_match"]
    fitted.save(tmp_path / "art")
    loaded = ErsiliaQuality.load(tmp_path / "art")
    assert (loaded.model_, loaded.scores_) == (fitted.model_, fitted.scores_)
    with pytest.raises(NotFittedError):
        _ = ErsiliaQuality().model_


def test_the_class_registry_follows_the_score_orders():
    from eosquality import _components, _registry

    assert list(_components.REFERENCE_CLASSES) == list(_registry.SCORE_ORDER)
    assert list(_components.TRAINING_CLASSES) == list(_registry.TRAINING_ORDER)
    for name, cls in {
        **_components.REFERENCE_CLASSES,
        **_components.TRAINING_CLASSES,
    }.items():
        assert cls.NAME == name and name in _registry.SCORE_NAMES
