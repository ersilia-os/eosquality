#!/usr/bin/env bash
#
# _fetch.sh — the two downloads a pre-fit needs. Sourced, never run:
#
#   source "$(dirname "${BASH_SOURCE[0]}")/_fetch.sh"
#
# Both functions print progress on stderr, write nothing on stdout and return
# non-zero on failure, with an 'error:' line that says why. They set no shell
# options, so the calling script decides how to react.

# Where an Ersilia Model Hub model keeps its training data, and the CSV files
# there that are not training sets (old layout).
TRAINING_DATA_PATH="model/framework/fit/training_data"
TRAINING_SIDECARS=(manifest.csv coverage.csv)
# The exit status of _training_record.py for "no record: read the old layout".
NO_TRAINING_RECORD=3
_FETCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# fetch_reference <model_id> <version> <library smiles.csv> <output csv>
#
# The model's predictions on the reference library, from isaura: pull (cloud →
# local MinIO), then read into a CSV. Needs `isaura` on PATH and the local
# engine running (`isaura engine --start`). PROJECT_NAME selects the isaura
# project (default isaura-public). The CSV is written to a partial file first,
# so an interrupted read is never taken for a finished download.
fetch_reference() {
    local model="$1" version="$2" library="$3" out="$4"
    local project="${PROJECT_NAME:-isaura-public}"
    local partial="$out.part"
    rm -f "$partial"
    if isaura pull -i "$library" -m "$model" -v "$version" -pn "$project" >&2 \
        && isaura read -i "$library" -m "$model" -v "$version" -pn "$project" -o "$partial" >&2 \
        && [[ -s "$partial" ]]; then
        mv -f "$partial" "$out"
        return 0
    fi
    rm -f "$partial"
    printf 'error: no predictions of %s %s could be read from %s\n' "$model" "$version" "$project" >&2
    return 1
}

# fetch_training <model_id> <version> <output dir>
#
# The model's training sets, one <output column>.csv each. Needs `eosvc` on
# PATH and a `python` with eosquality installed; no clone of the model
# repository and, for a public model, no credentials. FIT_ACCESS=private reads
# the private bucket instead (needs AWS credentials).
#
# The model's training data record, training_data.json in its git repository,
# says which data file trained which output; the files are in its eosvc
# storage, under training_data/data/, and each must match its sha256 in the
# record (scripts/_training_record.py). eosvc holds only the current data, so
# the record is read at the default branch, and the model's Release there must
# have the major version <version>. TRAINING_REF=<branch, tag or commit> reads
# the record there instead, without that check. A model with no record on its
# default branch is still in the old layout, one <output column>.csv each in
# training_data/, and is read from there after the same version check. Only a
# 404 for the record means "no record": any other failure stops.
fetch_training() {
    local model="$1" version="$2" out="$3"
    local stage status=0
    stage="$(mktemp -d)" || return 1
    python "$_FETCH_DIR/_training_record.py" record "$model" "$version" \
        "$stage/training_data.json" || status=$?
    if [[ $status -eq 0 ]]; then
        { _eosvc_download "$model" "$TRAINING_DATA_PATH/data" "$stage" \
            && python "$_FETCH_DIR/_training_record.py" copy "$stage/training_data.json" \
                "$stage/$model/$TRAINING_DATA_PATH" "$out"; } || status=$?
    elif [[ $status -eq $NO_TRAINING_RECORD ]]; then
        status=0
        _fetch_training_old_layout "$model" "$stage" "$out" || status=$?
    fi
    rm -rf "$stage"
    return $status
}

# _eosvc_download <model_id> <path> <stage dir>
#
# <path> of the model's eosvc storage, into <stage dir>/<model_id>/<path>.
_eosvc_download() {
    local model="$1" path="$2" stage="$3"
    local access="${FIT_ACCESS:-public}"
    # eosvc reads the bucket from access.json and the model from the folder name.
    mkdir -p "$stage/$model"
    printf '{"fit": "%s"}\n' "$access" > "$stage/$model/access.json"
    if ! (cd "$stage/$model" && EVC_REPO_NAME="$model" eosvc download --path "$path" >&2); then
        printf 'error: no training sets for %s: nothing at %s in its eosvc storage (%s)\n' \
            "$model" "$path" "$access" >&2
        return 1
    fi
}

# _fetch_training_old_layout <model_id> <stage dir> <output dir>
#
# The old layout, until every model has a record: one <output column>.csv per
# output in training_data/, next to sidecars that are not training sets. It
# has no model version: these are the training sets as they are stored now.
_fetch_training_old_layout() {
    local model="$1" stage="$2" out="$3"
    local file name sidecar skip n=0 status=0
    _eosvc_download "$model" "$TRAINING_DATA_PATH" "$stage" || return 1
    mkdir -p "$out"
    for file in "$stage/$model/$TRAINING_DATA_PATH"/*.csv; do
        [[ -f "$file" ]] || continue
        name="$(basename "$file")"
        skip=0
        for sidecar in "${TRAINING_SIDECARS[@]}"; do
            [[ "$name" == "$sidecar" ]] && skip=1
        done
        [[ $skip -eq 1 ]] && continue
        cp "$file" "$out/$name" || status=1
        n=$((n + 1))
    done
    if [[ $n -eq 0 ]]; then
        printf 'error: no training sets for %s: no <output column>.csv at %s in its eosvc storage\n' \
            "$model" "$TRAINING_DATA_PATH" >&2
        return 1
    fi
    printf 'training sets of %s: %d column file(s) (old layout)\n' "$model" "$n" >&2
    return $status
}
