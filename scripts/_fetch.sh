#!/usr/bin/env bash
#
# _fetch.sh — the two downloads a pre-fit needs. Sourced, never run:
#
#   source "$(dirname "${BASH_SOURCE[0]}")/_fetch.sh"
#
# Both functions print progress on stderr, write nothing on stdout and return
# non-zero on failure, with an 'error:' line that says why. They set no shell
# options, so the calling script decides how to react.

# What an Ersilia Model Hub model's eosvc storage calls its training sets, and
# the CSV files there that are not training sets.
TRAINING_DATA_PATH="model/framework/fit/training_data"
TRAINING_SIDECARS=(manifest.csv coverage.csv)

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

# fetch_training <model_id> <output dir>
#
# The model's training sets, one <output column>.csv each, from the model's own
# eosvc storage (model/framework/fit/training_data). Needs `eosvc` on PATH; no
# clone of the model repository and, for a public model, no credentials.
# FIT_ACCESS=private reads the private bucket instead (needs AWS credentials).
#
# eosvc storage has no model version: these are the training sets of the model
# as it is stored now.
fetch_training() {
    local model="$1" out="$2"
    local access="${FIT_ACCESS:-public}"
    local stage status=0
    stage="$(mktemp -d)" || return 1
    # eosvc reads the bucket from access.json and the model from the folder name.
    mkdir -p "$stage/$model" "$out"
    printf '{"fit": "%s"}\n' "$access" > "$stage/$model/access.json"
    if ! (cd "$stage/$model" && EVC_REPO_NAME="$model" eosvc download --path "$TRAINING_DATA_PATH" >&2); then
        printf 'error: no training sets for %s: nothing at %s in its eosvc storage (%s)\n' \
            "$model" "$TRAINING_DATA_PATH" "$access" >&2
        rm -rf "$stage"
        return 1
    fi
    local file name sidecar skip n=0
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
    rm -rf "$stage"
    if [[ $n -eq 0 ]]; then
        printf 'error: no training sets for %s: no <output column>.csv at %s in its eosvc storage\n' \
            "$model" "$TRAINING_DATA_PATH" >&2
        return 1
    fi
    printf 'training sets of %s: %d column file(s)\n' "$model" "$n" >&2
    return $status
}
