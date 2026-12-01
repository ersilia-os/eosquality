# Architecture

## Fit

```mermaid
flowchart LR
    subgraph inputs[Inputs]
        REF["Model predictions on the<br/>reference library<br/><i>key, input, outputs…</i>"]
        LIB[("Reference library folder<br/>smiles.csv · metadata.json<br/>connectivity_keys.npz<br/>physchem cache")]
    end

    REF --> SH["<b>shared/</b><br/>schema · eosframes scaler<br/>feature selection (≤10 medoids)"]
    LIB -- "check: same molecules, same order" --> SH

    SH --> TYP["<b>Typicality</b><br/>int8 density LUTs<br/>per-column pct, Q66, CDF"]
    SH --> EXT["<b>Extremity</b><br/>|scaled| position<br/>per-column pct, Q66, CDF"]
    LIB -- "connectivity keys" --> MAT["<b>Match</b> (ref_match, ref_scaffold)<br/>keys read from the library;<br/>the artifact keeps only the counts"]
    SH --> MAT
```

## Fit — training modality

```mermaid
flowchart LR
    TR["training_eosXXXX_vN/<br/><i>&lt;column&gt;.csv: smiles, key?</i>"] --> LD["load + standardise<br/>largest fragment · canonical<br/>merge duplicates<br/>one point per Morgan fingerprint"]
    LD --> SEL["select ≤ max_features columns<br/>(the reference's selection, or<br/>least-overlapping training sets)"]
    SEL --> IDX["<b>training/</b><br/>a Morgan index per distinct training set<br/>(self-kNN = leave-one-out)"]
    IDX --> TD["<b>Training distance</b> (trn_tanimoto)<br/>mean Morgan distance to the 5 nearest<br/>training molecules per column,<br/>Q66 → one value (pct + raw)"]
    LD --> TP["<b>Training physchem</b> (trn_physchem)<br/>217 descriptors (read from the library cache when it has the molecule), library scaler, clip ±10<br/>mean distance to the 5 nearest per column,<br/>Q66 → one value (pct + raw)"]
    LD --> TM["<b>Training match</b> (trn_match, trn_scaffold)<br/>connectivity layers of the molecules<br/>and of their Murcko scaffolds"]
```

## Run

```mermaid
flowchart LR
    Q["Query predictions<br/><i>key, input, outputs…</i>"] --> SCALE["validate schema<br/>scale + select features<br/>(once)"]
    LIB[("Reference library<br/>connectivity keys")] --> MAT
    SCALE --> TYP[Typicality] & EXT[Extremity]
    Q -- SMILES --> TQ["Query features (once)<br/>standardise · InChIKey layers<br/>physchem · per-column kNN"]
    TQ --> MAT["Match<br/>set lookup in the library keys"]
    TQ --> TDR["Training distance<br/>per column → 66th percentile"]
    TQ --> TPH["Training physchem<br/>per column → 66th percentile"]
    TQ --> TMA["Training match<br/>connectivity-layer lookup"]
    TDR & TPH & TMA --> DET["&lt;output&gt;.training_details.csv<br/>one row per query · 5 nearest training molecules"]
    TYP & EXT --> RDET["&lt;output&gt;.reference_details.csv<br/>per-column typicality and extremity"]
    TYP & EXT & MAT & TDR & TPH & TMA --> OUT["&lt;output&gt;.csv<br/>ref_* and trn_* columns: pct + raw<br/>(+ match and scaffold flags)"]
```

## Save layout

A fitted model is one file, `<eos_id>_<vN>_domain.zip`: a plain zip with the manifest and one folder per modality (either or both).

```
<eos_id>_<vN>_domain.zip
  manifest.json                           # model, scores, column limit, fit time, package versions,
                                          # and every file's size and SHA-256
  reference_mode/                         # iff fitted with -r/--reference
    shared/
      schema.json  scaler.json
      metadata.json                       # n_samples, library_id, library_path, format_version, …
      selected_columns.json
      reference_scaled.npz                # the scaled reference on its 16-bit grid, one array per column;
                                          # a run reads the columns it combines
    typicality/   state.json  count_luts.npy  density_hist.npy   # per-column tables only
    extremity/    state.json  level_counts.npy                   # per-column tables only
    match/        state.json                       # counts only; the keys live in the library folder
  training_mode/                          # iff fitted with -t/--training-sets
    training_sets/
      metadata.json                       # training_format_version, eos_id, version, columns
      columns.json  ids.json              # per column: its index and its molecule list; the ids of its molecules
      molecules.json                      # every training molecule: one list per distinct list (columns.json says which)
      indices/c000/ …                     # one per distinct training set: vector_index.h5, index.json
    training_distance/  state.json  loo_mean_distances.npz  # trn_tanimoto: one table per distinct training set
    training_physchem/  state.json  c000.npz …  # trn_physchem: one domain per distinct training set
    training_match/  state.json  connectivity_keys.npz   # trn_match, trn_scaffold: every key once, and which
                                          # distinct molecule list holds it
```

`fit` writes the file and `run` reads it as it is; the user never unpacks it. Internally, `load` extracts it into a temporary folder, checks every file against the sizes and checksums in `manifest.json`, and refuses a package that is incomplete or altered (`ArtifactIntegrityError`). The package holds only what `run` reads. The fit time is recorded once, in the manifest; no other file depends on when or where the fit ran, so fitting the same inputs twice gives the same files. Text files are UTF-8, and the `.npz` archives are compressed. Each score owns one folder, which is what lets a score be added or changed alone. The file names are defined in one module, `src/eosquality/_layout.py`.

A standalone score class (e.g. `Typicality().fit(...).save(folder)`) writes its own subfolder plus the `shared/` folder it needs directly into `folder`, unpacked. That is the same structure as one `reference_mode/`.
