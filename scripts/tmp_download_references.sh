#!/usr/bin/env bash
#
# tmp_download_references.sh — TEMPORARY. Download from isaura the predictions
# of a list of Ersilia Model Hub models on the reference library, one CSV each.
#
# For every model it runs the first two steps of build_quality.sh:
#   1. isaura pull  (cloud → local MinIO), with the library's smiles.csv as input
#   2. isaura read  → <OUT_DIR>/<model>_<version>.csv
#
# Each model is downloaded in its latest version in the remote store, read once
# from `isaura catalog --remote`. A model that is not in the catalog fails; it
# is never assumed to be v1 (isaura's own fallback). VERSION=vN forces one
# version for every model.
#
# A model whose CSV already exists is skipped, and a model that fails does not
# stop the others; the failures are listed at the end (exit status 1).
#
# Usage:
#   scripts/tmp_download_references.sh                 # the list below
#   scripts/tmp_download_references.sh eos4e40 eos3804 # only these
#   PROJECT_NAME=isaura-public OUT_DIR=data/reference scripts/tmp_download_references.sh
#
# Prerequisites: `isaura` and `eosquality` on PATH, the local isaura engine
# running (`isaura engine --start`), and the reference library where eosquality
# finds it (`eosquality setup`, ./data/indices/ or EOSQUALITY_REFERENCE_LIBRARY_PATH).

set -uo pipefail

log() { printf '%s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

MODELS=(
    eos6m2k eos1soi eos4e40 eos3804 eos8v1a eos80ch eos69jj
    eos18ie eos3f8h eos7iak eos5cl7 eos5nqn eos4an7 eos3dys
    eos43d6 eos9eyo eos5eya eos8jx6 eos8lcw eos5qya eos46ev
    eos7yti eos9bpi eos21dr eos6wb7 eos2e3s eos81zy eos5q52
)
[[ $# -gt 0 ]] && MODELS=("$@")

VERSION="${VERSION:-}"
PROJECT_NAME="${PROJECT_NAME:-isaura-public}"

command -v isaura >/dev/null 2>&1 || die "isaura not found on PATH"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# ./data/indices/ is one of the places the library is looked for.
cd "$ROOT" || die "cannot enter $ROOT"

REF_DIR="$(python -c 'from eosquality.library.identity import reference_library_path as f; print(f())' 2>/dev/null)" \
    || die "reference library not found; run 'eosquality setup' (or 'eosvc download --path data/indices/')"
REF_LIB="$REF_DIR/smiles.csv"
[[ -f "$REF_LIB" ]] || die "no smiles.csv in the library folder $REF_DIR"

OUT_DIR="${OUT_DIR:-$ROOT/data/reference}"
mkdir -p "$OUT_DIR" || die "cannot create $OUT_DIR"

log "library: $REF_DIR"
log "project: $PROJECT_NAME   version: ${VERSION:-latest}"

# One catalog call for every model: lines of "<model>/v<N>", colours stripped.
CATALOG=""
if [[ -z "$VERSION" ]]; then
    log "fetching the remote catalog of $PROJECT_NAME …"
    CATALOG="$(isaura catalog --remote -pn "$PROJECT_NAME" 2>/dev/null \
        | sed 's/\x1b\[[0-9;?]*[A-Za-z]//g' \
        | grep -oE 'eos[0-9][a-z0-9]{3}/v[0-9]+')" \
        || die "could not read the remote catalog of $PROJECT_NAME"
fi

latest_version() {
    # The highest v<N> of a model in the catalog; empty if it is not there.
    printf '%s\n' "$CATALOG" | grep -E "^$1/v[0-9]+$" | cut -d/ -f2 | sort -V | tail -n 1
}
log "output:  $OUT_DIR"

FAILED=()
N=${#MODELS[@]}
i=0
for MODEL_ID in "${MODELS[@]}"; do
    i=$((i + 1))
    if [[ ! "$MODEL_ID" =~ ^eos[0-9][A-Za-z0-9]{3}$ ]]; then
        log "[$i/$N] $MODEL_ID: invalid model id, skipped"
        FAILED+=("$MODEL_ID")
        continue
    fi
    MODEL_VERSION="${VERSION:-$(latest_version "$MODEL_ID")}"
    if [[ -z "$MODEL_VERSION" ]]; then
        log "[$i/$N] $MODEL_ID: not in the remote catalog of $PROJECT_NAME, FAILED"
        FAILED+=("$MODEL_ID")
        continue
    fi
    OUT="$OUT_DIR/${MODEL_ID}_${MODEL_VERSION}.csv"
    if [[ -s "$OUT" ]]; then
        log "[$i/$N] $MODEL_ID: $(basename "$OUT") exists, skipped"
        continue
    fi

    log "[$i/$N] $MODEL_ID: pulling $MODEL_VERSION …"
    # Written to a partial file first, so an interrupted read is never taken
    # for a finished download.
    PARTIAL="$OUT.part"
    rm -f "$PARTIAL"
    if isaura pull -i "$REF_LIB" -m "$MODEL_ID" -v "$MODEL_VERSION" -pn "$PROJECT_NAME" >&2 \
        && log "[$i/$N] $MODEL_ID: reading → $(basename "$OUT") …" \
        && isaura read -i "$REF_LIB" -m "$MODEL_ID" -v "$MODEL_VERSION" -pn "$PROJECT_NAME" -o "$PARTIAL" >&2 \
        && [[ -s "$PARTIAL" ]]; then
        mv -f "$PARTIAL" "$OUT"
        log "[$i/$N] $MODEL_ID: done ($(du -h "$OUT" | cut -f1))"
    else
        rm -f "$PARTIAL"
        log "[$i/$N] $MODEL_ID: FAILED"
        FAILED+=("$MODEL_ID")
    fi
done

log ""
log "finished: $((N - ${#FAILED[@]}))/$N models in $OUT_DIR"
if [[ ${#FAILED[@]} -gt 0 ]]; then
    log "failed: ${FAILED[*]}"
    exit 1
fi
