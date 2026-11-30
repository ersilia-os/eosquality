"""Shared fixtures: a tiny custom library (SMILES + match keys) and synthetic model outputs.

Built once per test session from ``tests/fixtures/smiles_700.csv`` (a random
sample of the canonical reference library): the first 600 molecules form
the reference, the last 100 are novel queries. Model outputs are simple
RDKit descriptors plus noise, with a few NaNs, so every score has
something to calibrate.
"""

from __future__ import annotations

import functools
import pathlib

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from eosquality.cli.build import build_library

DATA = pathlib.Path(__file__).parent / "fixtures"
N_REF = 600


def model_outputs(smiles: list[str], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        rows.append(
            [
                Descriptors.MolWt(mol),
                Descriptors.MolLogP(mol),
                rdMolDescriptors.CalcTPSA(mol),
                float(rdMolDescriptors.CalcNumAromaticRings(mol) > 0),
                rdMolDescriptors.CalcNumHBD(mol),
            ]
        )
    df = pd.DataFrame(rows, columns=["mw", "logp", "tpsa", "aromatic", "hbd"])
    df["noisy"] = df["logp"] + rng.normal(0, 1, len(df))
    df.loc[rng.choice(len(df), size=len(df) // 50, replace=False), "tpsa"] = np.nan
    df.insert(0, "input", smiles)
    df.insert(0, "key", [f"k{seed}_{i}" for i in range(len(df))])
    return df


@pytest.fixture(scope="session", autouse=True)
def _cached_descriptors():
    """Compute each molecule's RDKit descriptors once per test session.

    The same fixture molecules are scored by dozens of tests; the descriptors
    (milliseconds each) were most of the suite's run time.
    """
    from eosquality.library import physchem

    original = physchem._compute_one
    physchem._compute_one = functools.lru_cache(maxsize=None)(original)
    yield
    physchem._compute_one = original


@pytest.fixture(scope="session", autouse=True)
def _cached_index_files(tmp_path_factory):
    """Build the FPSim2 file of each distinct molecule set once per test session.

    Many tests fit the same training sets. FPSim2 builds an index with about
    2,000 PyTables queries, which take a second on most machines but over 20 s
    on some CI runners (Intel Xeon 6975P-C, Platinum 8573C), where the suite
    then ran for more than 20 minutes.
    """
    import hashlib
    import shutil

    from eosquality import vectorindex

    original = vectorindex.create_db_file
    cache = tmp_path_factory.mktemp("index_files")

    def cached(molecules, filename, *args, **kwargs):
        key = hashlib.sha256(repr((list(molecules), args, kwargs)).encode()).hexdigest()
        stored = cache / f"{key}.h5"
        if not stored.exists():
            original(molecules, str(stored), *args, **kwargs)
        shutil.copyfile(stored, filename)

    vectorindex.create_db_file = cached
    yield
    vectorindex.create_db_file = original


def resign(folder) -> None:
    """Rewrite the manifest's file list of an unpacked artifacts folder."""
    import json

    from eosquality._artifacts import file_table

    path = pathlib.Path(folder) / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"] = file_table(pathlib.Path(folder))
    path.write_text(json.dumps(manifest))


def package_json(package, member: str) -> dict:
    """A JSON file of an artifacts package."""
    import json
    import zipfile

    with zipfile.ZipFile(package) as archive:
        return json.loads(archive.read(member))


def package_members(package) -> list[str]:
    """Names of the files inside an artifacts package."""
    import zipfile

    with zipfile.ZipFile(package) as archive:
        return archive.namelist()


def edit_package(package, edit, *, sign: bool = True) -> None:
    """Change the files of an artifacts package in place.

    ``edit(folder)`` gets the unpacked folder. With ``sign`` the manifest's
    file list is rewritten afterwards, for the tests of what the loader does
    with a readable but wrong file; without it the checksum check refuses
    the edit first.
    """
    import tempfile

    from eosquality._files import pack_folder, unpack_zip

    package = pathlib.Path(package)
    with tempfile.TemporaryDirectory() as work:
        folder = pathlib.Path(work)
        unpack_zip(package, folder)
        edit(folder)
        if sign:
            resign(folder)
        package.unlink()
        pack_folder(folder, package)


@pytest.fixture(autouse=True)
def _no_user_library(tmp_path_factory, monkeypatch):
    """Hide the developer's own library from every test.

    A machine with the canonical library in ``~/.eosquality``, in
    ``./data/indices/`` or in the environment would otherwise resolve it (and
    its 1.2 GB physchem cache) in tests that expect none.
    """
    from eosquality.library import identity

    empty = tmp_path_factory.mktemp("user_cache")
    monkeypatch.setattr(identity, "user_cache_dir", lambda: empty)
    monkeypatch.chdir(empty)  # no ./data/indices/ here
    monkeypatch.delenv("EOSQUALITY_REFERENCE_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("EOSQUALITY_REFERENCE_BASE_URL", raising=False)


@pytest.fixture(scope="session")
def make_outputs():
    return model_outputs


@pytest.fixture(scope="session")
def smiles() -> list[str]:
    return list(pd.read_csv(DATA / "smiles_700.csv")["smiles"])


@pytest.fixture(scope="session")
def library(tmp_path_factory, smiles) -> pathlib.Path:
    """Custom library folder (SMILES, metadata, match keys) of the first N_REF molecules."""
    out = tmp_path_factory.mktemp("library")
    build_library(smiles[:N_REF], out, "test_library")
    return out


@pytest.fixture(scope="session")
def reference(smiles) -> pd.DataFrame:
    return model_outputs(smiles[:N_REF], seed=0)


@pytest.fixture(scope="session")
def query(smiles) -> pd.DataFrame:
    """60 novel molecules + 40 molecules that are in the reference."""
    return model_outputs(smiles[N_REF : N_REF + 60] + smiles[:40], seed=1)


@pytest.fixture(scope="session")
def training_dir(tmp_path_factory, smiles) -> pathlib.Path:
    """Training sets for three output columns of the fixture model.

    ``mw``, ``aromatic`` and ``hbd``, drawn from the 700-molecule fixture so
    some overlap the reference and queries. ``mw`` also carries a salt form
    and an exact duplicate of a molecule to exercise standardisation and
    merging.
    """
    folder = tmp_path_factory.mktemp("training") / "training_eos0aaa_v1"
    folder.mkdir()
    outputs = model_outputs(smiles, seed=2)
    mw = outputs.iloc[100:400][["input"]].rename(columns={"input": "smiles"})
    extra = pd.DataFrame({"smiles": [mw.smiles.iloc[0] + ".Cl", mw.smiles.iloc[1]]})
    pd.concat([mw, extra]).to_csv(folder / "mw.csv", index=False)
    for name, rows in (("aromatic", slice(300, 650)), ("hbd", slice(0, 250))):
        outputs.iloc[rows][["input"]].rename(columns={"input": "smiles"}).to_csv(
            folder / f"{name}.csv", index=False
        )
    return folder
