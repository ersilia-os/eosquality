# Command-line interface

There are two steps, plus a one-time setup:

```bash
eosquality setup                                                    # once per install
eosquality fit -r reference_eos4e40_v1.csv -a eos4e40_v1_domain.zip # once per model
eosquality run -i query_eos4e40_v1.csv -a eos4e40_v1_domain.zip -o quality_eos4e40_v1.csv
```

Many Ersilia Model Hub models are already fitted. For those, `eosquality catalog` and `eosquality fetch` replace the `fit` step.

**Names carry the model.** There is no `--eos-id` or `--version` flag. The model id and version are read from the names of the files and folders, which must follow the eosframes rule `[prefix_]<eos_id>_<version>`, e.g. `reference_eos4e40_v1.csv`, `training_eos4e40_v1/`, `quality_eos4e40_v1.csv`. The artifacts are one file with the ending `_domain.zip` after that name: `eos4e40_v1_domain.zip`. The prefix is free; `<eos_id>` is `eos` + a digit + three characters, `<version>` is `v` + a number. Within a command every such name must give the same model, and `run` also checks it against the model the artifacts were fitted for. The query of `run` (`-i`) is exempt: it can have any name. Anything else stops with an error, for example:

```
✖ error: the names disagree on the model: --reference reference_eos4e40_v1.csv is eos4e40 v1, --artifacts eos7m30_v1_domain.zip is eos7m30 v1.
```

**Two modalities.** `fit` fits each modality whose data you give it, and every score of it unless excluded. Score names are prefixed by modality: `ref_` for the reference modality, `trn_` for the training modality. `run` always computes every score in the artifacts.

| `fit` gets | Scores |
|---|---|
| `-r/--reference` (predictions on the reference library) | `ref_typicality`, `ref_extremity`, `ref_match` and `ref_scaffold` |
| `-t/--training-sets` (per-output-column training sets) | `trn_tanimoto`, `trn_physchem`, `trn_match` and `trn_scaffold` |
| both | both, on the same columns (below) |

```bash
eosquality fit -r reference_eos4e40_v1.csv -t training_eos4e40_v1/ -a eos4e40_v1_domain.zip  # both
eosquality fit -t training_eos4e40_v1/ -a eos4e40_v1_domain.zip                              # training only
eosquality fit -r reference_eos4e40_v1.csv -a eos4e40_v1_domain.zip --exclude ref_match      # skip a score
```

**Depth of the training modality.** What each training file contains decides which training scores its column gets, with no flags involved. SMILES give four things: `trn_tanimoto` (distance to the 5 nearest training molecules over Morgan fingerprints, raw and as a percentile of the training set's own leave-one-out distances), `trn_physchem` (the same in standardised physicochemical descriptor space), `trn_match` (1 if the same structure, by InChIKey connectivity layer, is in a training set) and `trn_scaffold` (the same for the Murcko scaffold; empty for acyclic molecules), plus the nearest training neighbours in the details file (`run --details`).

**Common behaviour:**
- **Terminal output.** Every command prints curated progress to stderr, in the style of the other Ersilia tools (ZairaChem, Olinda). Each command has its own accent colour:
  - a header panel with the inputs;
  - a section per modality, made of numbered steps (`▪ Step i/N · …`) that close with a timed `✓` line and a short result;
  - small tables where useful: training columns, the score summary of `run`;
  - a final summary panel with the outputs and the log file.

  Warnings appear in between. With `-v`, DEBUG messages and full tracebacks are shown too. Progress bars appear only on an interactive terminal.
- **Log files.** Every record, DEBUG included, goes to a log file with `module:function:line` context:
  - `fit`: next to the artifacts file, with its name and `.log` (`eos4e40_v1_domain.log`). It is not inside the file: the log names local paths, and the file is meant to be shared. If a fit fails, its log is kept in a temporary file whose path is printed.
  - `run`: `<output stem>.log` next to the scores CSV, e.g. `quality_eos4e40_v1.log`.

  When a command fails, the error and its traceback are recorded in its log.

  Variable values are never written into tracebacks, so SMILES don't leak into logs.
- **Exit status.** Errors print as `✖ error: …` and exit with status 1; success exits with 0.
- **Invalid molecules.** Query rows whose `input` SMILES is missing or does not parse are not an error. Their structure-based scores (`ref_match`, `ref_scaffold` and the `trn_` scores) are NaN, and a warning names the rows. The output-based scores, `ref_typicality` and `ref_extremity`, are still computed.
- **Cores.** `fit`, `run` and `build` spread the RDKit work (descriptors, standardisation, structure keys) over every core, and over none with `-j 1`. A pool starts only for a few hundred molecules or more.
- `fit`, `run` and `build` refuse to overwrite an existing output path.

## `eosquality setup`

Sets eosquality up: fetches the canonical reference library folder (SMILES, metadata, match keys and the physchem descriptor cache, about 1.3 GB) from the public S3 bucket into `~/.eosquality/indices/<library>/`.

`fit` and `run` never use the network; only `setup`, `catalog` and `fetch` do. If a valid cached copy already exists, nothing is fetched. `EOSQUALITY_REFERENCE_BASE_URL` overrides the S3 source.

| flag | default | |
|---|---|---|
| `--force`, `-f` | off | fetch again even if cached |
| `--verbose`, `-v` | off | |

## `eosquality catalog`

Lists the pre-fitted models in the [public store](reference-library.md#pre-fitted-store), for the reference library of the installed release: one row per file, with the model, its version, the eosquality version it was fitted with, the file size and the upload date. The fitting version comes from each file's manifest, read with a few small range requests; no file is downloaded.

```bash
eosquality catalog
```

The store is read over plain HTTPS; no eosvc or AWS credentials are needed. `EOSQUALITY_STORE_BASE_URL` overrides the source. The only flag is `--verbose`, `-v`.

## `eosquality fetch`

Downloads the artifacts file of one or more pre-fitted models, ready for `run -a`.

```bash
eosquality fetch eos4e40                 # the highest version in the store
eosquality fetch eos4e40_v1 eos42ez -o models/
```

A model is named by its identifier, which takes the highest version the store has, or by identifier and version (`eos4e40_v1`). Every name is checked against the store before anything is downloaded. Each file is written as `<eos_id>_<vN>_domain.zip`, under a temporary name until it is complete and checked to be that model's file, so a failed download leaves nothing behind. A file already there with the stored size is kept and reported as `already there`; a different file of that name is an error unless `--force` is given.

| flag | default | |
|---|---|---|
| `--output`, `-o` | `.` | folder to write into, created if missing |
| `--force`, `-f` | off | download again, replacing a file already there |
| `--verbose`, `-v` | off | |

`fetch` does not check that the installed package can read the file: `run` does, and refuses artifacts of another format (see [artifact compatibility](reference-library.md#artifact-compatibility)).

## `eosquality fit`

Fits the quality scores of one model and saves the artifacts.

**Reference CSV** (`-r`). It needs a `key` column, an `input` column (SMILES) and one numeric column per model output. The `input` column must equal the reference library's SMILES, in library order; this also fixes its size.

**Training folder** (`-t`). It holds one `<output_column>.csv` per output column:
- a `smiles` column (or `input`);
- optional `key`, used to name training molecules in the details file.

Other columns, such as labels, are ignored.

When `-r` is also given, every file must name one of its output columns. Columns without a file simply have no training scores.

Training SMILES are standardised: largest fragment, then canonical isomeric SMILES. Unparsable SMILES are dropped, duplicate molecules are merged, and molecules with the same Morgan fingerprint count once in the distance scores. Columns with fewer than 20 molecules are skipped. The fit prints a table of the loaded columns (molecules, rows dropped as unparsable) and warns once with the total.

**Both inputs.** With both `-r` and `-t`, the reference modality uses only the output columns that have a usable training set (at least 20 valid molecules); the other columns are left out of every score. Feature selection then keeps at most `--max-features` (default 100) of the remaining columns, and both modalities use those same columns: the training scores are fitted on the selected columns only. So `trn_in_training` means "a training molecule of one of the selected columns". Training sets cannot be added to existing artifacts later: fit both together.

**Artifacts file** (`-a`). One new file, `[prefix_]<eos_id>_<version>_domain.zip`: a plain zip holding everything `run` needs (see [diagram.md](diagram.md#save-layout)). An existing file is refused. Do not unpack or edit it: `run` reads it as it is and checks every file inside against the manifest.

**Excluding scores** (`--exclude`). Takes score names, comma-separated or repeated: `--exclude ref_match`, `--exclude ref_match,trn_physchem`. An unknown name is an error. Naming a score of a modality you did not give is ignored. Excluding every score of a given input is an error (nothing to fit).

| flag | default | |
|---|---|---|
| `--reference`, `-r CSV` | — | reference modality: the model's predictions on the reference library |
| `--training-sets`, `-t DIR` | — | training modality: per-column training sets |
| `--artifacts`, `-a ZIP` | required | new artifacts file, `<eos_id>_<vN>_domain.zip` |
| `--max-features N` | `all` | most output columns to score; see below |
| `--jobs`, `-j N` | -1 | worker processes for the RDKit descriptors (every core up to 16 by default, 1 for none); only used for 200 or more molecules |
| `--exclude SCORES` | none | scores not to fit, from `ref_typicality`, `ref_extremity`, `ref_match`, `trn_tanimoto`, `trn_physchem`, `trn_match` |
| `--verbose`, `-v` | off | |

At least one of `-r` and `-t` is required.

**Column limit** (`--max-features`). By default there is no limit: a model is scored on all of its output columns. `--max-features N` keeps at most `N` of them: with a reference, it clusters the columns on the correlation of their predictions and keeps one per cluster; with `-t` alone, it clusters them on how many training molecules they share (columns from one screening panel group together) and keeps the largest set of each cluster. The value is recorded in the artifacts (`max_features` in the manifest, `null` without a limit). Each column adds to the file, about 2.8 MB for the reference modality (mostly its scaled reference values), so a limit is a way to keep the file of a very large panel small. A column left out at fit time cannot be scored at run time; to score fewer columns of a fitted model, use `run --columns`.

### The reference library

`fit -r` looks up the canonical library locally, in this order:
1. `$EOSQUALITY_REFERENCE_LIBRARY_PATH` (a library folder, used as is)
2. `./data/indices/<library>/`
3. `~/.eosquality/indices/<library>/`

`fit` never downloads anything; run `eosquality setup` first.

## `eosquality run`

Scores a query CSV against saved artifacts. Every score that was fit is computed; choose which scores to compute at fit time.

**Combining columns** (`--columns`). Each score is computed per output column, and the columns are then combined into one value per molecule. By default every fitted column is combined. `--columns` takes the names of the fitted columns to combine instead, comma-separated or repeated: `--columns ames,herg`. An unknown name is an error that lists the fitted columns. The query must still hold every column the model was fitted on. See [concepts.md](concepts.md#combining-the-output-columns).

The artifacts file and the output must be named for the same model, which must be the one the artifacts were fitted for. The query file can have any name.

The output CSV contains:
- the query's `key` and `input` (or `smiles`) columns, if present;
- for typicality and extremity, a `_pct` column and a `_raw` column; for `ref_match`, the `ref_match` and `ref_scaffold` flags (1 / 0, `ref_scaffold` empty for a query with no scaffold);
- for the training modality, `trn_tanimoto_pct`, `trn_tanimoto_raw`, `trn_physchem_pct`, `trn_physchem_raw` (a similarity, 1 = identical, 0 = no closer than a random library pair), `trn_match` and `trn_scaffold` (see [api.md](api.md#runresult)). `trn_match` and `trn_scaffold` are 1 / 0, and `trn_scaffold` is empty for a query with no scaffold.

With `--details`, two more CSVs are written next to the scores CSV, each only when the artifacts have the matching scores:
- `<output stem>.reference_details.csv` (typicality or extremity fitted): one row per query with `<column>_typicality_raw` / `_pct` and `<column>_extremity_raw` / `_pct` for every combined output column (see [api.md](api.md#reference_details)).
- `<output stem>.training_details.csv` (training scores fitted), e.g. `quality_eos4e40_v1.training_details.csv`: one row per query with the query's `key` and `input`, its `trn_*` scores, and the 5 nearest training molecules over the combined output columns (SMILES, keys, similarities, and the columns each belongs to). See [api.md](api.md#training_details).

For a training-only artifact, the query only needs SMILES, in an `input` or `smiles` column (`key` is optional).

| flag | default | |
|---|---|---|
| `--input`, `-i PATH` | required | query CSV |
| `--artifacts`, `-a PATH` | required | folder written by `fit` |
| `--output`, `-o CSV` | required | scores CSV, ending in `.csv` (must not exist; with `--details`, nor may its details CSVs) |
| `--details` | off | also write the reference and training details CSVs |
| `--columns NAMES` | every fitted column | output columns to combine into each score |
| `--jobs`, `-j N` | -1 | worker processes for the RDKit descriptors (every core up to 16 by default, 1 for none) |
| `--verbose`, `-v` | off | |

Artifacts written by an older eosquality format fail with a "refit" message.

## `eosquality build` (maintainers)

Builds a reference-library folder from a SMILES CSV that has a `smiles` column. Each SMILES is standardised (largest fragment, canonical isomeric), and the connectivity layers of the molecules and of their Murcko scaffolds are written once, so `ref_match` and `ref_scaffold` are exact lookups. The folder holds:
- `smiles.csv`
- `metadata.json` (the library's identity, `library_name`)
- `connectivity_keys.npz` (the sorted unique connectivity layers of the molecules and of their scaffolds)
- `physchem_hashes.npy` and `physchem_raw.npy` (the raw physchem descriptors of the standardised molecules, a cache that the training scores read instead of recomputing the descriptors of molecules the library already holds; about 1.2 GB)

The output folder must not exist (an existing one is refused, as for `fit` and `run`). The folder is written whole or not at all: it is built next to the output and renamed once complete, so an interrupted build leaves nothing to clean up. `metadata.json` records the RDKit version, which `fit` and `run` check. The library name is the CSV file name without its extension, and it must be a library id such as `ersilia_reference_library_v1`; pass `--name` to give another name explicitly (for a test library). The descriptors dominate the time: about 6 ms per molecule, so the 1.35M-molecule library takes about 30 minutes on this machine's cores (a few hours on one). See [reference-library.md](reference-library.md).

| flag | default | |
|---|---|---|
| `--input`, `-i PATH` | required | library CSV |
| `--output`, `-o PATH` | required | new library folder |
| `--name NAME` | CSV file stem | library identity (`library_name`) |
| `--jobs`, `-j N` | -1 | worker processes for the standardisation and the keys (every core up to 16 by default) |
| `--max-samples N` | all | truncate the input (testing) |
| `--verbose`, `-v` | off | |

## Reproducing the example results

`scripts/run_all_scores.sh` fits every reference score for every `data/examples/reference/emh_paper_<eos>_v1.csv`, with the training scores when `data/examples/training/training_<eos>_v1/` exists. It then scores every matching `data/examples/query/*_1000_<eos>_v1.csv` query set, writing artifacts to `data/examples/artifacts/` and scores to `data/examples/scores/` (override the base folder with `OUT_DIR=`). The example data are not in git: fetch them with `eosvc download --path data/examples/` and the library with `eosvc download --path data/indices/` (see `access.json`). The whole storage layout is in [reference-library.md](reference-library.md#storage-layout). The figure scripts in `scripts/figures/` read those CSVs (see [status.md](status.md)).
