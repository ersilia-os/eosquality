# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`eosquality` scores Ersilia Model Hub predictions for how they compare with the same model's predictions on a fixed reference library (about 1.35M molecules). There are two calibrated scores, typicality and extremity, and two exact-match flags, `ref_match` and `ref_scaffold`, against the reference library. The calibrated scores describe the model's own behaviour, **not** ground truth. See `docs/concepts.md`.

## Setup

```bash
conda create -n eosquality python=3.12
conda activate eosquality
pip install -e ".[dev]"        # add ",viz" for the figure scripts (stylia)
```

The canonical library folder (`smiles.csv`, `metadata.json`, `connectivity_keys.npz`, and the optional physchem cache `physchem_hashes.npy` + `physchem_raw.npy`) lives under `data/indices/ersilia_reference_library_v0/` (gitignored, via eosvc) or `~/.eosquality/indices/<library>/` (`eosquality setup`). Library resolution looks in `./data/indices/` relative to the **current working directory**. When running from elsewhere, set `EOSQUALITY_REFERENCE_LIBRARY_PATH`.

## Common Commands

```bash
ruff check src tests scripts     # lint (org config + bugbear/pyupgrade)
ruff format src tests scripts    # formatting: ruff format only, no black
pre-commit install               # runs ruff-check and ruff-format on commit
pytest -q                        # ~1 min; builds a tiny custom library from tests/fixtures/
bash scripts/run_all_scores.sh   # refit + score the 5 example models into data/examples/ (~20 min)
bash scripts/build_quality.sh eos4e40 v1   # pre-fit one Hub model into output/<library>/ and upload it; UPLOAD=0 to skip (needs isaura and eosvc; downloads via scripts/_fetch.sh, predictions kept in data/reference/)
conda run -n stylia python scripts/figures/<figure>.py   # writes docs/figures/
```

**Storage (eosvc).** `data/` holds the library folder (`indices/<library>/`, whose `smiles.csv` is the one copy of the molecule list) and the examples with their outputs (`examples/{reference,training,molecules,query,artifacts,scores}/`; `molecules/` holds the query sets as SMILES lists, `query/` each model's predictions on them). `output/` holds only the store of pre-fitted Hub models, `output/<library>/<eos_id>_<vN>_domain.zip` (the very file `fit` writes and `run` reads), named after eosframes' `<eos_id>_<vN>_transformer.json`. The training sets of Hub models are not here: each model keeps a record of them in its git repository (`model/framework/fit/training_data/training_data.json`, which file trained which output) and the files in its eosvc storage (`training_data/data/`), from where `build_quality.sh` downloads them (`scripts/_training_record.py`, called by `fetch_training`; models without a record are read from the old layout, one `<output column>.csv` each in `training_data/`). See `docs/reference-library.md`.

The package is installed in editable mode. A long `run_all_scores.sh` run imports `src/` at each CLI call, so edits made while it runs leak into later models. Pin a snapshot with `PYTHONPATH=<frozen copy>/src`.

## Architecture

The package is organized as **per-score components** (one class per score) on top of two **shared upstream layers**, plus a thin orchestrator and a few flat infrastructure modules.

### Two modalities

- **reference**: the model's predictions on the reference library. It covers typicality, extremity and the match flags, and the `shared/` tier, saved under `<artifacts>/reference_mode/`.
- **training**: the model's per-output-column training sets. It covers the `training/` package (`training_sets/` on disk) and the `training_*` components, saved under `<artifacts>/training_mode/`.

**Names.** Components have short internal names (`match`, `training_distance`: attributes, classes, artifacts subfolders). Their public **score names** are prefixed by modality, `ref_` or `trn_` (`ref_match`, `trn_tanimoto`); `_registry.SCORE_NAMES` maps one to the other. Public names are used for the output columns, the run metadata keys (`<score>_<key>`), `exclude=` / `--exclude` and `ALL_SCORES`.

Each modality is fitted only when its data is given (`fit -r`, `fit -t`, or both), and every score of it unless excluded. With both, the training sets are loaded first and the reference is restricted to the output columns with a usable training set (`quality._restrict_outputs`), so `max_features` (no limit by default) selects among them, and the training modality is fitted on `shared.selected_columns` only (`_training_modality.select_training_columns`); there is no adding training later (`-a` must be new). `run` computes every fitted score, combining every fitted column or the subset given as `columns=` / `--columns` (checked by `_columns.resolve_columns`, the one check, which the orchestrator and each score call).

### Per-score components — `scores/`

Each score subclasses one of the two modality bases in `scores/_base.py`: `ReferenceComponent` (its upstream is the shared fit state, `shared_`) or `TrainingComponent` (its upstream is the training sets, `training_`). Their common base, `ScoreComponent`, handles fit bookkeeping (kept in memory only) and save/load:
- `save(root)` writes the upstream state (`shared/` or `training_sets/`), then the component's own subfolder.
- `save_component(root)` writes only the component's own subfolder.
- `load(root, shared=None)` / `load(root, training=None)` reads the upstream state from disk unless it is passed in.

Subclasses implement `fit`, `run`, `_save_own`, `_load_own` and `is_fitted_`. Read the upstream state through `self.shared_` / `self.training_` (they raise when it is missing) rather than asserting on the private attribute, and check saved columns with `_check_columns`.

Scores are described in `docs/concepts.md`; what to know about the code:

- **`scores/_percentile_score.py`** — `PercentileScore`, the base of typicality and extremity. **Fit learns per-column distributions only** (`_fit_columns`); nothing is combined across columns at fit and no whole-model table is saved. **Run** validates and scales once, computes per-feature values and per-column percentiles, combines the chosen columns at Q66 and calibrates against the reference's own Q66 over the same columns: `_column_calibration(columns)` builds that table from `shared.reference_levels` with `_calibration` (row blocks) and keeps the last one in memory (`_calibrated`). `anchor_` (the reference mean over every column, ~0.5) is computed the same way when asked for. A subclass defines `_per_feature`, `_percentiles` (both take `idx`, the positions of a column subset), `_fit_columns` and how its columns are saved. The common file is `state.json`. Needs only `SharedFitState`, including its scaled reference.
  - **`typicality.py`** — per-column int8 count LUTs (`count_luts.npy`), linearly interpolated between levels so the density is continuous in the value; a 65536-bin histogram of the reference's own densities (`density_hist.npy`) gives the percentile table `pct_tables_` (derived by `percentile_tables`, not saved).
  - **`extremity.py`** — `min(|scaled|, 1)`; per-column counts of the reference on the 32768 levels of the 16-bit grid (`level_counts.npy`), from which `pct_tables_` is derived (`_calibration.percentile_tables`, shared with typicality).
  - Per-column raw values and percentiles are `per_feature` / `per_feature_pct`, written to `reference_details`.
- **`scores/reference_match.py`** — `ReferenceMatch` (`ref_match` + `ref_scaffold`, `Int64` 1 / 0). The InChIKey connectivity layer of the standardised query, and of its Murcko scaffold, looked up in the **reference library's** keys. The keys are library-level: `eosquality build` writes `connectivity_keys.npz` into the library folder; `library/reference.ReferenceLibrary.match_keys` reads them and refuses an RDKit other than the recorded `rdkit_version`; the artifact keeps only the counts (`state.json`) and finds the library again through `shared.metadata` (`library_id`, `library_path` for a custom one). No calibration, no `_raw`.
- **`scores/_match_keys.py`** — what `ReferenceMatch` and `TrainingMatch` share: `connectivity_layer`, `_scaffold`, `_layers` (parallel inside `parallel.workers`), `_flags` (binary search in the sorted key array), key file read/write.
- **`scores/training_distance.py`** — `TrainingDistance` (a `TrainingComponent`): one value per molecule for the whole model, built per column without pooling the training sets. Per column: 1 − mean Tanimoto (Morgan) to the `K_NEIGHBORS = 5` nearest training molecules (a query that is a training molecule drops itself), calibrated by `_cdf_score` against the column's leave-one-out values from the index's self-kNN (`loo_mean_distances.npz`). Both published columns are **similarities, higher is closer**: `trn_tanimoto_pct` is `1 −` the Q66 across columns of the calibrated percentiles, `trn_tanimoto_raw` `1 −` the Q66 of the raw distances. The details table has the 5 nearest training molecules over all columns (deduplicated, with `nn_columns`) and `trn_in_training`.
- **`scores/training_physchem.py`** — `TrainingPhyschem` (a `TrainingComponent`): the same method in physchem space. Mean Euclidean distance to the 5 nearest training molecules over RDKit descriptors scaled with the library's shipped scaler (`library/physchem_scaler.json`, `library/physchem.canonical_scaler`) and clipped to ±10; `scores/_physchem_domain.py` holds the per-column domain (pure numpy, nothing pickled; the scaled training matrix is saved, float32). `trn_physchem_pct = 1 − Q66` of the calibrated distances; `trn_physchem_raw = 1 − d / PAIR_MEDIAN` (18.70, `scripts/physchem_pair_median.py`), unclipped; the distance, `trn_physchem_dist`, is in the details file. Each distinct training molecule is described once across columns. No cutoff (see `docs/concepts.md`).
- **`scores/training_match.py`** — `TrainingMatch` (`MatchScore` + `TrainingComponent`): `trn_match` and `trn_scaffold` over the union of the training molecules of the combined columns; the artifact is two sorted string arrays plus, per distinct molecule list (`TrainingFitState.molecule_keys`), a packed-bit row saying which keys it holds (`connectivity_keys.npz`, `allow_pickle=False`; `state.json` maps columns to rows).
- **`scores/_query.py`** — `QueryFeatures` (the per-run cache of standardised SMILES, InChIKey layers, physchem descriptors and per-index kNN searches, built once in `ErsiliaQuality.run` and passed to the match and training scores), `_nearest_training` (top-(k+1) neighbours, dropping the one that is the query itself) and `query_keys`. It imports `VectorIndex` for typing only, so the reference scores do not import FPSim2.
- **`scores/_match.py`** — `MatchScore` and `MatchRunResult`, the run shared by `ReferenceMatch` and `TrainingMatch`; a subclass provides its known keys (`_known_keys`) and its prefix.
- **`scores/_training_helpers.py`** — the two constants of the training kNN scores (`K_NEIGHBORS`, `SUMMARY_QUANTILE`).
- **`scores/_calibration.py`** — the calibration maths, pure numpy: `_cdf_score` is the single CDF implementation (mid-rank, NaN passes through; a higher raw value gives a higher score), `_sorted_finite` builds a CDF table, and `q66` is the single NaN-ignoring Q66 that combines per-column values into one value per molecule.
- **`scores/_inputs.py`** — the shared state as scaled inputs: `_make_pipeline`, `_make_query_repr`, `_reference_repr` (reuses `shared.ref_repr` when row-aligned), `_resolve_shared`.
- **`utils/smiles.py`** — `standardize` / `standardize_all` (largest fragment, canonical isomeric): the one definition of the same molecule, used by the library build, the training sets and every query.

### Shared upstream layers

- **`training/`** — the training-modality tier.
  - `data.py`: `TrainingColumn` and `load_training(folder, output_columns=None)`. One `<column>.csv` per output column (`smiles` or `input`, optional `key`; other columns are ignored). Standardisation via `utils/smiles.standardize` (largest fragment, canonical isomeric). Duplicate molecules are merged, and `TrainingColumn.smiles` keeps one molecule per distinct Morgan fingerprint (the index and the physchem domain are built on these; a set with many stereoisomer copies would otherwise have leave-one-out distances of 0), while `all_smiles` keeps every molecule for `trn_match` and `trn_in_training`. Columns with fewer than 20 molecules are skipped.
  - `state.py`: `TrainingFitState` (columns, a per-column `VectorIndex` shared by columns with the same molecule set (`TrainingColumn.signature`; columns are stored sorted so a panel's columns coincide), `eos_id`, `version`), plus `fit_training`, `save_training_state` and `load_training_state`. `TrainingFitState.set_keys` maps each column to its distinct training set (`c000`, …): the one grouping the saved layout and every training score use. `molecule_keys` does the same for the full molecule lists (`m000`, …), which can differ within one set (stereoisomers); `molecules.json` and `trn_match` use it.
  - Persisted under `<artifacts>/training_mode/training_sets/` with its own `TRAINING_FORMAT_VERSION` (independent of `ARTIFACT_FORMAT_VERSION`).

- **`shared/`** — `SharedFitState` (`state.py`), `fit_shared` (`fit.py`) and `save_shared` / `load_shared` (`io.py`, one module because the two define one format). The package `__init__` imports nothing, so loading a model does not import SciPy or eosframes.
  - **Contents.** schema, eosframes scaler params, metadata, selected_columns and the scaled reference on its 16-bit grid (`ref_levels`, int16, saved as `reference_scaled.npz`, one array per column). `ref_repr` (the same matrix as floats) and `reference_ids` (its row labels) exist at fit time only and are not saved.
  - **`levels.py`.** `quantize` / `dequantize` / `snap`: scaled values live on a 16-bit grid (`round(x × 32767)`), the reference (`fit_shared`) and every query (`scores/_inputs._make_query_repr`) alike, so a query equal to a reference molecule has exactly its values. `load_shared` does not read the matrix: `SharedFitState.reference_levels(columns)` reads the columns a run combines, when typicality or extremity first needs them.
  - **`metadata.py`.** Defines `FitMetadata`, which carries `library_id`, `library_path` (custom libraries only) and `format_version` (`ARTIFACT_FORMAT_VERSION`, currently 15). `load_shared` rejects other format versions with `ArtifactVersionError`.

### Orchestrator + flat infrastructure modules

- **`quality.py`** — `ErsiliaQuality`.
  - **`ErsiliaQuality(verbose=False)`**; there is no other configuration.
  - **`fit(reference=None, training_sets=None, *, eos_id, version="v1", exclude=(), max_features=None, library=None)`.** For the reference: checks unique keys, loads the library (`ReferenceLibrary`: the canonical one unless `library`) and checks that its SMILES match the reference (no separate size minimum), with training sets drops the outputs without a usable training set, then fits shared once, then each component of `SCORE_ORDER` not in `exclude`. Excluding every reference score is a `ValueError`. `library` is for programmatic use and tests; the CLI has no such flag.
  - **`run(query, *, columns=None)`.** Validates and scales the query once and returns `RunResult(scores, metadata)`. `columns` is the subset of `columns_` (the fitted columns) to combine; the modality functions get it as `combine`, `None` when it is every column. The run's warnings and score table are in `_run_report.py`. Score columns come in `ref_<score>_pct, ref_<score>_raw` pairs, plus the `ref_match` / `ref_scaffold` flags; metadata keys are prefixed with the score name (`ref_match_n_molecules`); typicality and extremity emit `anchor` (their mean over the reference, ~0.5), and `n_reference` and `columns` (the columns combined) are written once, at the top level. `tests/test_roundtrip.py::test_metadata_keys_are_stable` pins this contract.
  - **`save` / `load`** live in `_artifacts.py` and work on **one file**, `<eos_id>_<vN>_domain.zip`: `save` writes `save_folder` into a temporary folder and packs it (`_files.pack_folder`, deterministic); `load` unpacks into a temporary folder kept on the instance (`_unpacked`) and calls `load_folder`. Folders are not accepted. `save_folder` writes `reference_mode/` (`shared/` once, then `save_component` for each score) and `training_mode/` (`training_sets/` plus training components), each only if fitted, plus `manifest.json`. `load` verifies the manifest, then reads the modalities and scores it lists, and rejects the old flat layout. The fit and run of the reference modality live in `_reference_modality.py`, and those of the training modality in `_training_modality.py`; score names, orders and constants (`DEFAULT_MAX_FEATURES`, `SCORE_NAMES`, `split_exclude`) are in `_registry.py` (constants only, so the CLI can read them cheaply), and the name → class maps `REFERENCE_CLASSES` and `TRAINING_CLASSES` are in `_components.py`, the one place that imports every score class (it checks at import that they agree with the registry's orders). The modality modules are plain functions: `fit_reference` and `fit_training_modality` return `(state, components)` and the orchestrator stores them (`_assign`); they never touch the orchestrator. Outside `quality.py`, read `eq.model_`, `eq.scores_` and `eq.modalities_` rather than private attributes. `fit_reference` drops `shared.ref_repr` once the scores are fitted (about 1 GB for 100 columns).
- **`vectorindex.py`** — `VectorIndex`, the Morgan/FPSim2 kNN index. Used by the training scores (one per training column), not by the reference modality.
  - **API.** `build`, `load` (the self-kNN distances are fit-only: `build` keeps them in memory and never writes them, so a loaded index has none), `query`, `self_knn_distances`, and the properties `index_dir` and `smiles`. `load` refuses an RDKit different from the one that built the index.
  - **Build.** Always fresh (a temporary folder per fit); the SMILES must be unique.
  - **Single-threaded queries.** FPSim2 queries run with `n_workers=1` on purpose, because the order of tied neighbours is unstable with more threads.
  - **Query fingerprints once.** `query_fingerprints` builds them with FPSim2's own functions, and `QueryFeatures` reuses them for every index of a run (`query(..., fingerprints=)`); FPSim2 would otherwise parse and fingerprint each SMILES again per index.
- **`preprocess.py`** — `PreprocessPipeline`, a thin wrapper around `eosframes.fit` / `transform`.
- **`schema/`** — `Schema` / `ColumnSpec` and column inference / validation.
- **`library/`** — library identity, the library folder and the descriptor functions.
  - `_layout.py`: the names of a library folder's files (`REQUIRED_FILES`, `CACHE_FILES`), constants only, shared by build, download, identity and the readers.
  - `identity.py` resolves the canonical library locally: env override → `./data/indices/` → `~/.eosquality/`, and checks that a folder is a library (`is_library_cached_and_valid`). It never touches the network and does not import `download.py`.
  - `download.py` is used only by `eosquality setup`; the streaming itself is `utils/remote.download_file`.
  - `build.py`: `build_library`, what `eosquality build` runs (library logic, so not in `cli/`; `cli/build.py` re-exports it).
  - `reference.py`: `ReferenceLibrary` (the folder's SMILES, metadata, `validate_smiles` and `match_keys`).
  - `physchem.py` holds the RDKit descriptor functions and the shipped physchem scaler (`trn_physchem`).
  - `physchem_cache.py`: the library's raw descriptors as a cache (`write_cache` at `build`; `describe(smiles)` reads the cached rows and computes the rest, so values are identical either way). `describe` is what the training scores call; it finds the canonical library with `default_cache()`, which never raises or downloads, and ignores a cache from another RDKit or descriptor set.
- **`cli/`** — the dispatcher is `cli/__init__.py:main(argv=None)`. Subcommands: `setup`, `catalog`, `fetch`, `fit`, `run` and (maintainers) `build`. `_common.run_command(fn, verbose=, command=)` turns the curated console on in the command's colour and prints failures as `✖ error:` lines. `_common` also holds what the commands share: `read_csv(path, what)` (the one CSV reader, any failure becomes a `CliError`), `resolve_model(paths, artifacts)` (the model named by a command's paths) and the common options. With `-v`, a `CliError` also prints the traceback of its cause. Each command opens with a `summary_panel` header and ends with a summary panel. `fit` stages its log next to the artifacts file, with its name and `.log`, never inside it (`staged_log`); `run` writes `<output>.log`.
  - `fit -r CSV -t DIR -a ZIP --max-features N|all --exclude SCORES -j N -v`. `-a` must be a new file named `[prefix_]<eos_id>_<vN>_domain.zip` (`identifiers.package_stem`).
  - `run -i CSV -a ZIP -o CSV --details --columns NAMES -j N -v`; with `--details`, the training details go to `<output stem>.training_details.csv` and the per-column typicality and extremity (when fitted) to `<output stem>.reference_details.csv`; without it only the scores CSV (and the log) is written.
  - **Names carry the model.** There are no `--eos-id` / `--version` flags: the `-r` / `-t` / `-a` names (fit) and `-a` / `-o` names (run; the query `-i` can have any name) must each parse as `[prefix_]<eos_id>_<vN>` (eosframes' rule, `utils/identifiers._STEM_RE`) and agree (`model_from_names`); `run` also checks them against the artifacts' model.
- **`utils/`**
  - Output is in two layers, as in ZairaChem and Olinda; both write through one shared stderr Rich console.
    - `console/` (a package: `_core` state and status lines, `steps`, `display`, `bars`, `fmt`, all re-exported by `console/__init__.py`): the curated, user-facing layer. It provides `section()`, `Steps(n)` (`▪ Step i/N` + a timed `✓` line), `detail`, `table`, `summary_panel`, `progress` (only on a TTY), `STEP_COLORS` per command, and the path/size/time formatting. It is silent until `console.enable()` is called, by the CLI or by verbose library use.
    - `logging.py`: the diagnostic layer, a loguru logger bound with `extra["eosquality"]` on a `RichHandler`. It prints WARNING by default and DEBUG with `set_verbosity(True)`, which also enables the console. `log_file(path)` adds a DEBUG file sink for one command (`module:function:line`, `diagnose=False`, no rotation or retention) and records any exception escaping the block, with its traceback. The `eosframes` stdlib logger is routed into it (`ROUTED_LOGGERS`).
  - `parallel.py`: `map_rows` and `workers(n)`. In-process by default: a pool is started only when the caller passes `n_jobs` or runs inside `workers(n)` (the CLI does, `-j/--jobs`, default every core) and the input reaches `min_items` (200 for the physchem descriptors). Workers are always spawned (`fork` from a parent that already runs threads can deadlock a child) and inherit one BLAS thread each, because multi-threaded BLAS in every worker made the pool slower than one process. Library code must never start one by default — with the "spawn" start method a pool started from a user's unguarded script re-executes that script in every worker (`tests/test_robustness.py::test_library_code_never_starts_a_process_pool`).
  - `identifiers.py`: EOS id / version parsing; `model_from_name` / `model_from_names` for the CLI naming rule.
- **`store.py`** — the public store of pre-fitted models, read over plain HTTPS (no eosvc, no credentials): `list_models` (the S3 listing of `<store_base_url()>/<library>/`, paginated; only `<eos_id>_<vN>_domain.zip` names, versions sorted as numbers; `manifests=True` also reads each file's `manifest.json` by HTTP range requests through `_RemoteFile`, for the eosquality version it was fitted with, which `catalog` shows), `resolve` (a bare id is its highest version), `fetch_entry` / `fetch_model` (partial file, size and manifest check, then rename). `StoreError`. `eosquality.catalog()` (a DataFrame) and `eosquality.fetch()` are its API, `catalog` and `fetch MODEL... -o DIR --force` its commands. `EOSQUALITY_STORE_BASE_URL` overrides the source. Imports no heavy module (`tests/test_startup.py`); `tests/test_store.py` serves a fake bucket from a local HTTP server.
- **`utils/remote.py`** — the one place that opens a URL: `open_url`, `read_text`, `read_range`, `download_file` (timeout, Content-Length check), `download_progress`, `RemoteError` (base of `LibraryDownloadError` and `StoreError`). Only `setup`, `catalog` and `fetch` use the network.
- **`utils/versions.py`** — `package_version(name)`, the one lookup of an installed version (`"unknown"` from a source tree).
- **`exceptions.py`** — `SchemaError`, `NotFittedError`, `IncompatibleArtifactsError`, and its subclasses `ArtifactVersionError` and `ArtifactIntegrityError` (the files do not match the manifest).

### Save layout

See `docs/diagram.md`: one zip, `<eos_id>_<vN>_domain.zip`, with `manifest.json`, `reference_mode/` and `training_mode/` at its root. Dataset information lives once, in `reference_mode/shared/metadata.json`. `manifest.json` holds the model, the fitted scores, the column limit (`max_features`), the fit time, the package versions and the size and SHA-256 of every file; `load` verifies the files against it first (`_artifacts.verify_manifest`, `ArtifactIntegrityError`) and loads the scores it lists. The folder holds only what `run` reads: no log, no timestamps outside the manifest, no fit-only arrays, so the same fit gives the same files (`tests/test_artifacts.py`).

Every file name is a constant in `_layout.py`, and every artifact file is written through `_files.py` (`write_json`, `write_lines`, `save_arrays`: UTF-8, `\n`, compressed `.npz` without timestamps). Do not write artifact files with bare `open`, `np.savez` or name literals.

### When adding new functionality

1. Decide whether it's a **score component**, **shared upstream state**, or **infrastructure**.
2. For a new score, subclass `ScoreComponent` under `scores/<name>.py`, modelled on `Typicality` (shared state only) or `ReferenceMatch` (reads the library). Then add it to `SCORE_ORDER` (or `TRAINING_ORDER`) and `SCORE_NAMES` (its `ref_` / `trn_` public name) in `_registry.py`, to `REFERENCE_CLASSES` (or `TRAINING_CLASSES`) in `_components.py`, and, if its `run` takes other arguments or publishes other columns than the existing ones, to `_run_component` / `run_reference` (or `run_training`).
3. For new shared upstream state, extend `SharedFitState` (always on, cheap).
4. Any change to what saved files mean (formula, layout, calibration) must bump `ARTIFACT_FORMAT_VERSION` in `shared/metadata.py` (or `TRAINING_FORMAT_VERSION` in `training/state.py`). The store of pre-fitted models must then be refitted, so batch such changes.
5. Add tests under `tests/`; the `library`, `reference` and `query` fixtures in `conftest.py` build a tiny custom library.

## Code Conventions

- **Formatting and linting** use ruff only (`ruff format`, `ruff check`); black is not used. Ruff's `target-version` follows `requires-python` (py311), not the org template's py310.
- **Dependencies** in `pyproject.toml` are ranges (the tested version up to the next major), so the package installs next to other tools. RDKit, FPSim2 and eosframes stay exact, because their versions are recorded in or fix the format of saved libraries, indices and artifacts; bump them deliberately. The dev tools (pytest, ruff, pre-commit) are exact. CI installs the newest allowed versions, which is what catches a breaking release.
- **CLI** is built with Click (`cli/`); commands raise `CliError` for user-facing errors, and `run_command` turns them into `✖ error:` lines and exit status 1. The library fetch command is `setup`, matching the other Ersilia tools.
- **Output:** user-facing status goes through `utils/console/` (steps, panels), never through `logger.info`. `logger` is for diagnostics, which go to the log file and appear on screen only with `-v`. Library code narrates fit/run with `console.section` + `console.Steps`, which are no-ops while the console is off.
- **Size limits:** modules stay under 600 lines and functions under 80; split them before they grow past that. `console.table` prints at most `MAX_TABLE_ROWS` (15) and then `… and N more`, so a 41-column fit does not flood the terminal; the full table is in the log file.
- **Start-up imports:** `import eosquality` and the CLI must not import pandas, scikit-learn, SciPy, RDKit, FPSim2 or eosframes, which take about 2 s (`import eosquality` also stays free of numpy, rich and loguru). The package `__init__` resolves its classes lazily (PEP 562 `__getattr__`), `_registry.py` holds constants only, and CLI modules import heavy modules inside command bodies, using `TYPE_CHECKING` for annotations. `tests/test_startup.py` enforces this.
- **Docstrings:** every public module, class, function and method in `src/` and `scripts/` has a NumPy-style docstring, with `Parameters` and `Returns` sections where they apply. Test functions in `tests/` are exempt from the docstring rules; pytest test names and fixtures are self-describing.

## Documentation Maintenance

User-visible docs live in two places:
- `README.md` is the landing page only: install, quick start, links to docs. Keep it compact, with no diagrams.
- `docs/` holds everything else.

Keep both current in the same pass as the code. When any user-visible change lands, update the corresponding doc alongside the implementation. Do not let docs describe removed or deprecated behavior; stale docs are worse than no docs.

Scope of "user-visible" and where it's documented:
- Output columns exposed by `RunResult.scores` and other public DataFrame/dataclass fields → `docs/api.md`.
- Python API signatures (`ErsiliaQuality.fit(...)`, `run(...)`, `save(...)`, `load(...)`) → `docs/api.md`.
- CLI subcommands, flags, and defaults → `docs/cli.md`.
- Workflow narrative (how many steps the user sees, what each produces) → `docs/cli.md` and `docs/diagram.md`.
- Concept/math explanations when the underlying formula changes → `docs/concepts.md`.
- Versioning policy, library identity, compatibility guarantees, maintainer release steps → `docs/reference-library.md`.
- Current results, figures, limitations, open questions → `docs/status.md` (regenerate `docs/figures/` with `scripts/figures/`).
- Install command or top-level pitch → `README.md`.

Prefer editing existing sections over appending a "Changelog". The docs describe the *current* state, not history; git log is authoritative for history. If context about a removed feature is worth preserving, put it in the PR description or commit message, not in the docs.

## Interaction Style

Use the `AskUserQuestion` tool extensively before and during any non-trivial task. This includes:

- Clarifying the intent or scope of a request before starting
- Confirming design choices (e.g., module names, function signatures, data formats) before implementing
- Checking assumptions about domain context (e.g., what a model input/output represents biologically)
- Verifying before deleting, refactoring, or restructuring existing code

Prefer asking over assuming, even when the request seems clear.
