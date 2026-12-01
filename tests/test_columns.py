"""Combining a subset of the fitted output columns at run time (``columns=``)."""

import shutil

import numpy as np
import pandas as pd
import pytest
from conftest import edit_package, package_members
from test_cli import _err, _run, files  # noqa: F401  (the CLI fixture and helpers)

from eosquality import ErsiliaQuality
from eosquality.exceptions import IncompatibleArtifactsError

SUBSET = ["mw", "hbd"]
PCT_SCORES = ("typicality", "extremity")


@pytest.fixture(scope="module")
def fitted(reference, library):
    return ErsiliaQuality().fit(reference, eos_id="eos0aaa", library=library)


@pytest.fixture(scope="module")
def both(reference, library, training_dir):
    return ErsiliaQuality().fit(
        reference, training_dir, eos_id="eos0aaa", library=library
    )


def _only(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return frame[["key", "input", *columns]]


def test_every_column_is_the_default(fitted, query):
    default = fitted.run(query)
    named = fitted.run(query, columns=list(reversed(fitted.columns_)))
    pd.testing.assert_frame_equal(default.scores, named.scores)
    assert default.metadata["columns"] == fitted.columns_ == named.metadata["columns"]


def test_nothing_is_combined_at_fit_time(fitted, tmp_path):
    """The artifact holds per-column tables only; a run builds the rest."""
    fitted.save(tmp_path / "art")
    assert not [m for m in package_members(tmp_path / "art") if "aggregate" in m]
    fresh = ErsiliaQuality.load(tmp_path / "art")
    assert fresh.typicality._calibrated is None
    assert fresh.reference_typicality_ == pytest.approx(0.5, abs=0.01)


def test_a_subset_scores_as_a_fit_on_those_columns(fitted, reference, query, library):
    alone = ErsiliaQuality().fit(
        _only(reference, SUBSET), eos_id="eos0aaa", library=library
    )
    expected = alone.run(_only(query, SUBSET))
    result = fitted.run(query, columns=SUBSET)
    pd.testing.assert_frame_equal(result.scores, expected.scores, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(
        result.reference_details, expected.reference_details, atol=1e-12, rtol=0
    )
    assert result.metadata["columns"] == SUBSET
    assert not result.scores.equals(fitted.run(query).scores)


def test_a_subset_is_uniform_on_the_reference(fitted, reference):
    result = fitted.run(reference, columns=SUBSET)
    for name in PCT_SCORES:
        assert result.scores[f"ref_{name}_pct"].mean() == pytest.approx(0.5, abs=0.01)
        assert result.metadata[f"ref_{name}_anchor"] == pytest.approx(0.5, abs=0.01)


def test_columns_are_given_in_any_order(fitted, query):
    forward = fitted.run(query, columns=SUBSET)
    backward = fitted.run(query, columns=list(reversed(SUBSET)))
    pd.testing.assert_frame_equal(forward.scores, backward.scores)
    assert backward.metadata["columns"] == SUBSET  # fitted order


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        (["mw", "nope"], "unknown column"),
        (["mw", "mw"], "repeats"),
        ([], "empty"),
        ("mw", "list of names"),
    ],
)
def test_bad_columns_are_refused(fitted, query, columns, message):
    with pytest.raises(ValueError, match=message):
        fitted.run(query, columns=columns)


def test_a_subset_survives_save_and_load(fitted, query, tmp_path):
    fitted.save(tmp_path / "art")
    assert "reference_mode/shared/reference_scaled.npz" in package_members(
        tmp_path / "art"
    )
    loaded = ErsiliaQuality.load(tmp_path / "art")
    pd.testing.assert_frame_equal(
        fitted.run(query, columns=SUBSET).scores,
        loaded.run(query, columns=SUBSET).scores,
    )
    # A loaded model saved again keeps the scaled reference.
    loaded.save(tmp_path / "again")
    again = ErsiliaQuality.load(tmp_path / "again")
    pd.testing.assert_frame_equal(
        loaded.run(query, columns=SUBSET).scores,
        again.run(query, columns=SUBSET).scores,
    )


def test_combining_needs_the_scaled_reference(fitted, query, tmp_path):
    fitted.save(tmp_path / "art")
    edit_package(
        tmp_path / "art",
        lambda folder: (
            folder / "reference_mode" / "shared" / "reference_scaled.npz"
        ).unlink(),
    )
    loaded = ErsiliaQuality.load(tmp_path / "art")
    for columns in (None, SUBSET):
        with pytest.raises(IncompatibleArtifactsError, match="scaled reference"):
            loaded.run(query, columns=columns)


def test_training_scores_follow_the_subset(
    both, reference, query, library, training_dir, tmp_path
):
    assert both.columns_ == ["mw", "aromatic", "hbd"]
    for name in SUBSET:
        shutil.copy(training_dir / f"{name}.csv", tmp_path / f"{name}.csv")
    alone = ErsiliaQuality().fit(
        _only(reference, SUBSET), tmp_path, eos_id="eos0aaa", library=library
    )
    expected = alone.run(_only(query, SUBSET))
    result = both.run(query, columns=SUBSET)
    pd.testing.assert_frame_equal(result.scores, expected.scores, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(result.training_details, expected.training_details)
    assert result.metadata["trn_tanimoto_columns"] == SUBSET
    assert result.metadata["trn_physchem_columns"] == SUBSET
    for cell in result.training_details["nn_columns"].dropna():
        names = {n for molecule in cell.split("|") for n in molecule.split(";")}
        assert names <= set(SUBSET)


def test_training_match_counts_only_the_chosen_columns(both, query):
    everything = both.run(query)
    one = both.run(query, columns=["hbd"])
    assert (
        one.metadata["trn_match_n_molecules"]
        < everything.metadata["trn_match_n_molecules"]
    )
    # A molecule known to one column is known to the model, never the reverse.
    assert (one.scores["trn_match"] <= everything.scores["trn_match"]).all()
    assert one.scores["trn_match"].sum() < everything.scores["trn_match"].sum()
    # ref_match does not depend on the columns.
    pd.testing.assert_series_equal(
        one.scores["ref_match"], everything.scores["ref_match"]
    )


def test_training_only_fit_takes_columns(training_dir, query):
    eq = ErsiliaQuality().fit(training_sets=training_dir, eos_id="eos0aaa")
    assert eq.columns_ == ["aromatic", "hbd", "mw"]
    result = eq.run(query[["key", "input"]], columns=["aromatic"])
    assert result.metadata["trn_tanimoto_columns"] == ["aromatic"]
    assert not result.scores.equals(eq.run(query[["key", "input"]]).scores)


def test_cli_columns(files, query, capsys):  # noqa: F811
    fit = ["fit", "-r", files["reference"], "-a", files["artifacts"]]
    assert _run(fit) == 0
    run = ["run", "-i", files["query"], "-a", files["artifacts"]]
    assert _run([*run, "-o", files["output"], "--columns", "hbd, mw"]) == 0
    assert "columns2of6" in _err(capsys)
    scores = pd.read_csv(files["output"])
    expected = ErsiliaQuality.load(files["artifacts"]).run(query, columns=SUBSET).scores
    np.testing.assert_allclose(
        scores["ref_extremity_pct"], expected["ref_extremity_pct"], atol=1e-9
    )
    other = str(files["tmp"] / "other_eos0aaa_v1.csv")
    assert _run([*run, "-o", other, "--columns", "mw", "--columns", "nope"]) == 1
    assert "unknowncolumn(s)nope" in _err(capsys)
