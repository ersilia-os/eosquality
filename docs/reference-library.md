# Reference library

## Identity and versioning

Each major version of `eosquality` ships exactly one reference library, `ersilia_reference_library_vN` (`LIBRARY_ID` in `src/eosquality/library/identity.py`). Its molecules are the [canonical Ersilia reference library](https://github.com/ersilia-os/ersilia-model-hub-maintained-inputs).

The same name is used everywhere:
- the `library_name` field in the library folder's `metadata.json`
- the source CSV stem given to `eosquality build`
- the library folder under `data/indices/`
- the user-cache folder
- the S3 path segment

The library's `vN` must equal the package's major version. Importing a release where they disagree raises an error.

**When to bump.** Any change that alters scores needs a new library, and therefore a new package major version. That covers adding or removing molecules, correcting SMILES, and anything that changes the connectivity keys. Edits to metadata only do not.

**Status.** The package is currently `0.4.1` with library `ersilia_reference_library_v0` (1,355,109 molecules).

## Artifact compatibility

Saved artifacts record the following in `reference_mode/shared/metadata.json`:
- `library_id`
- `eosquality_version`
- `format_version` (the on-disk layout and score semantics; currently 15)
- `library_path` (for custom libraries)

The training modality is versioned separately: `training_mode/training_sets/metadata.json` holds `training_format_version` (currently 18). Adding or changing the training modality therefore never invalidates reference artifacts.

The artifacts of a model are one file, `<eos_id>_<vN>_domain.zip`. Its `manifest.json` records the fit time, the column limit (`max_features`), the versions of Python, eosquality, RDKit, eosframes, FPSim2 and numpy, and the size and SHA-256 of every file.

`ErsiliaQuality.load` rejects artifacts in these cases:
- the file is not a readable zip, a file inside is missing or differs in size or checksum from the manifest, or the manifest itself is missing → `ArtifactIntegrityError`; download or copy the artifacts again;
- the RDKit differs from the one that built the training indices → `IncompatibleArtifactsError`; install that RDKit or refit;
- the format version is different, the manifest lists no files, or the artifacts are a folder (the form written before format 14) → `ArtifactVersionError`; refit;
- the library is not this install's canonical library and no custom library path is recorded → `IncompatibleArtifactsError`;
- the package major version is different → `IncompatibleArtifactsError`.

The last two are checked for every reference artifact, with or without `ref_match`.

When an artifact is fit on the canonical library, only its identity is stored, not a path, so the artifact is portable between machines. The library is resolved again at run time (see [cli.md](cli.md#the-reference-library)).

When an artifact is fit against a custom library (`library=` in the Python API, or any library whose name is not the canonical id, such as one found through `EOSQUALITY_REFERENCE_LIBRARY_PATH`), the absolute path of that library folder is stored, and the folder must still exist when `run` is called: `ref_match` reads its keys from it. A typicality/extremity-only artifact does not need the library at run time.

## Storage layout

Large files are not in git. They are kept in S3 with [eosvc](https://github.com/ersilia-os/eosvc), under `data/` and `output/` (both public, see `access.json`):

```
data/
  indices/ersilia_reference_library_v0/           the library folder (what `eosquality setup` downloads);
                                                  its smiles.csv is the library's molecule list
  examples/                                       the five example models (scripts/run_all_scores.sh)
    reference/emh_paper_<eos_id>_v1.csv           reference predictions
    training/training_<eos_id>_v1/<column>.csv    training sets
    molecules/<set>_1000.csv                      the five query sets as SMILES lists
    query/<set>_1000_<eos_id>_v1.csv              each model's predictions on them
    artifacts/<eos_id>_v1_domain.zip              fitted artifacts, one file per model
    scores/scores_<set>_1000_<eos_id>_v1.csv      scores, with their details files and logs
output/
  ersilia_reference_library_v0/                   the store of pre-fitted models, and nothing else
    <eos_id>_<vN>_domain.zip
```

`data/` holds the library and everything about the examples, including their outputs. `output/` holds only the pre-fitted store.

## Pre-fitted store

`output/<library>/<eos_id>_<vN>_domain.zip` is the pre-fitted quantifier of one Ersilia Model Hub model: one folder per reference library and one file per model version, as in the [eosframes](https://github.com/ersilia-os/eosframes) store of transformers (`<eos_id>_<vN>_transformer.json`). The file is exactly what `fit` writes and `run` reads: there is no separate packaging step. Every file has both the reference and the training scores: the store holds only models whose training sets are known.

**Use.** List the store, download one file and pass it to `run`:

```bash
eosquality catalog
eosquality fetch eos4e40
eosquality run -i query.csv -a eos4e40_v1_domain.zip -o quality_eos4e40_v1.csv
```

`catalog` and `fetch` read the public bucket over plain HTTPS (`https://eosvc-public.s3.amazonaws.com/eosquality/output/<library>/`), without eosvc or credentials; from Python they are `eosquality.catalog()` and `eosquality.fetch()`. Inside a clone, `eosvc download --path output/ersilia_reference_library_v0/` fetches the whole store. `run` checks the file against its manifest, so an incomplete download is refused. The rules of [artifact compatibility](#artifact-compatibility) apply: a pre-fit is read only by a package with the same major version and artifact format, and `ref_match` needs the RDKit recorded in the library.

**Build (maintainers).** `scripts/build_quality.sh <eos_id> <vN>` downloads the model's training sets and its predictions on the library, and fits them straight into the store file. The training sets come from the model's training data record and eosvc storage (below; no clone of the model repository is needed, and no credentials for a public model); the predictions come from [Isaura](https://github.com/ersilia-os/isaura) and are kept in `data/reference/<eos_id>_<vN>.csv` (local, not in git), so a model whose file is already there is not downloaded again. Both downloads are the functions of `scripts/_fetch.sh`. A model with no stored training sets is refused: the store has no reference-only fits. `TRAINING_DIR=<folder>` uses a local folder of column files instead, and `FIT_ACCESS=private` reads a private model's storage. The script uses the library wherever `eosquality` finds it (after `eosquality setup`, or in `./data/indices/`), needs the local Isaura engine running (`isaura engine --start`) when it has to download predictions, and keeps only the zip (the fit log is deleted). It then uploads that one file to the store with `eosvc upload`, replacing the file stored for that model and version; this needs AWS credentials that can write to the bucket. `UPLOAD=0` fits without uploading.

**Training sets of a Hub model.** A model keeps its training data record, `model/framework/fit/training_data/training_data.json`, in its git repository, and the data files the record names in its eosvc storage, under `training_data/data/`. Each entry of the record's `endpoints` names an output column (`name`) and, when that output was trained on data of its own, its file (`file`) and the file's `sha256`. `fetch_training` (through `scripts/_training_record.py`) reads the record from GitHub, downloads `data/` with eosvc, checks each file against its `sha256` and writes it as `<output column>.csv`. A file without a `sha256` in the record is refused, since nothing else ties the record to the stored data. Only outputs trained on labels of their own get a file (status `extracted`, `renamed` or `shared_fit`): `derived` and `auxiliary` outputs, such as an uncertainty, have none of their own, as in the old layout. The `libraries` of a record, such as the pretraining set of a Representation model, are datasets of the whole model and not of one output, so they are not used; a model that has only libraries is refused, with the reason. A confidential model is refused too: the store is public. eosvc keeps only the current data, and a record always describes the current weights, so the record is read at the model's default branch, and the major version of the `Release` in the model's metadata there must be the version being fitted; otherwise the build stops. `TRAINING_REF=<branch, tag or commit>` reads the record there instead, without that check: `refs/pull/<n>/head` for a record still in review, or `HEAD` to use the current record for an older version. A model with no record on its default branch is read from the old layout, one `<output column>.csv` each in `training_data/` in eosvc, after the same version check. A private model repository looks to GitHub like one with no record, so it is read from the old layout too.

The script checks that no local library path is recorded. The same fit gives the same file, apart from the fit time in its manifest. Refit and upload again after any change of `format_version`, of the library, or of the pinned RDKit or FPSim2.

**Trust.** The training index (`vector_index.h5`, written by FPSim2 through PyTables) contains pickled Python objects, which are executed when the file is read. Use pre-fits from the Ersilia bucket only. The manifest detects an incomplete or damaged download; it does not authenticate the source.

## Library folder contents

| file | content |
|---|---|
| `smiles.csv` | the library SMILES, in order; a model's reference predictions must be for exactly these molecules, in this order |
| `metadata.json` | `library_name` (the identity), `n_samples`, number of keys, `rdkit_version` (the RDKit the keys were built with), eosquality version, build timestamp |
| `connectivity_keys.npz` | the sorted unique InChIKey connectivity layers of the (standardised) molecules and of their Murcko scaffolds, for `ref_match` / `ref_scaffold` |
| `physchem_hashes.npy`, `physchem_raw.npy` | a cache: the raw RDKit physchem descriptors (float32) of the standardised molecules, keyed by a 64-bit hash of the SMILES. `trn_physchem` reads a molecule's row from it instead of computing it (about 6 ms per molecule); a training set or query shares part of its molecules with the library (13% of eos42ez's, 43% of the example drugs, by exact standardised SMILES). Optional: without it, or with another RDKit than `rdkit_version`, the descriptors are computed and the scores are identical |

**Version pinning.** The connectivity keys depend on the RDKit version (InChI generation and scaffold perception can change between releases). The build records the RDKit version in `metadata.json`, and reading the keys (at `fit` and at `run`) raises `IncompatibleArtifactsError` if the installed RDKit differs, rather than returning keys that may disagree. Install the recorded RDKit, rebuild the library, or exclude `ref_match`. Libraries built before the version was recorded are not checked.

## Releasing a new library (maintainers)

1. Bump `LIBRARY_ID` and the package major version together.
2. Build the library folder from the new Ersilia SMILES CSV:
   ```bash
   eosquality build --input ersilia_reference_library_v1.csv \
                    --output data/indices/ersilia_reference_library_v1/
   ```
   The CSV's name gives the library its identity. Its molecules are written into the folder as `smiles.csv`, so the CSV is not stored separately. The connectivity keys take a few minutes and the physchem descriptors about 25 minutes for the 1.35M molecules.
3. Upload the folder with [eosvc](https://github.com/ersilia-os/eosvc). The repo's `access.json` routes `data/` to the public bucket:
   ```bash
   eosvc upload --path data/indices/ersilia_reference_library_v1/
   ```

## Releasing the package (maintainers)

1. Bump `version` in `pyproject.toml` (and the version named in `docs/status.md` and above), merge, and tag the merge commit `vX.Y.Z`.
2. Publish a GitHub release for the tag. The `Release` workflow builds the wheel and sdist, checks that the tag equals the package version, and uploads them to PyPI through trusted publishing (no token is stored). To publish an existing tag by hand: Actions > Release > Run workflow, with the tag.
3. One-time setup: on pypi.org add a (pending) trusted publisher for `eosquality` with owner `ersilia-os`, repository `eosquality`, workflow `release.yml`, environment `pypi`; create the `pypi` environment in the repository settings.

A PyPI version cannot be uploaded twice; fix a bad release with the next version.
