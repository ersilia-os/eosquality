#!/usr/bin/env bash
#
# build_quality.sh — pull → fit → store a pre-fitted eosquality
# quantifier for one Ersilia Model Hub model.
#
# Given a model identifier and a version, this script:
#   1. pulls the model's precalculations from the isaura store (cloud → local)
#      using the Ersilia reference library as the molecule set,
#   2. exports them to a CSV (the model's reference predictions),
#   3. fits eosquality on them together with the model's training sets,
#      data/training/training_<model>_<version>/<output column>.csv, writing the artifacts
#      file output/<ref-library>/<model>_<version>_domain.zip
#
# That file is what `eosquality run -a` reads; nothing is unzipped.
#
# Usage:
#   scripts/build_quality.sh <model_id> <version>
#   PROJECT_NAME=isaura-private scripts/build_quality.sh eos4e40 v1
#
# Prerequisites:
#   - `isaura` and `eosquality` on PATH
#   - local isaura MinIO engine running (`isaura engine --start`)
#   - the reference library, wherever eosquality finds it: `eosquality setup`
#     (~/.eosquality/), ./data/indices/ or EOSQUALITY_REFERENCE_LIBRARY_PATH.
#     Its smiles.csv is the molecule list given to isaura
#
# Only the zip is kept: the fit log is deleted (it names local paths, and
# output/ is uploaded as a whole). Nothing is uploaded. All progress goes to stderr; stdout prints only the
# final zip path.

set -euo pipefail

log() { printf '%s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

# --- args -------------------------------------------------------------------
if [[ $# -ne 2 ]]; then
    die "usage: $(basename "$0") <model_id> <version>  (e.g. eos4e40 v1)"
fi

MODEL_ID="$1"
VERSION="$2"
PROJECT_NAME="${PROJECT_NAME:-isaura-public}"

# The eosquality naming rule (utils/identifiers.py): model_id =
# eos<digit><3 alnum>, version = 'v' + integer.
[[ "$MODEL_ID" =~ ^eos[0-9][A-Za-z0-9]{3}$ ]] \
    || die "invalid model id '$MODEL_ID' (expected eos<digit><3 alphanumeric>, e.g. eos4e40)"
[[ "$VERSION" =~ ^v[0-9]+$ ]] \
    || die "invalid version '$VERSION' (expected v<integer>, e.g. v1)"

# --- tooling checks ---------------------------------------------------------
command -v isaura     >/dev/null 2>&1 || die "isaura not found on PATH (pip install the isaura package)"
command -v eosquality >/dev/null 2>&1 || die "eosquality not found on PATH (pip install eosquality)"

# --- constants --------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# ./data/indices/ is one of the places the library is looked for.
cd "$ROOT"

# The library eosquality itself will use for the fit: same lookup, same folder.
REF_DIR="$(python -c 'from eosquality.library.identity import reference_library_path as f; print(f())' 2>/dev/null)" \
    || die "reference library not found; run 'eosquality setup' (or 'eosvc download --path data/indices/')"
REF_BASENAME="$(basename "$REF_DIR")"
REF_LIB="$REF_DIR/smiles.csv"
[[ -f "$REF_LIB" ]] || die "no smiles.csv in the library folder $REF_DIR"
log "library: $REF_DIR"

SNAPSHOT="${MODEL_ID}_${VERSION}"
TRAINING="$ROOT/data/training/training_${SNAPSHOT}"
# The store holds only models whose training sets are known: no reference-only fits.
compgen -G "$TRAINING/*.csv" >/dev/null \
    || die "no training sets for ${MODEL_ID} ${VERSION}: expected data/training/training_${SNAPSHOT}/<output column>.csv"

# --- work dir (names must parse as [prefix_]<eos_id>_<version>) -------------
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

REFERENCE="$WORK/${SNAPSHOT}.csv"

# --- 1. pull: cloud → local MinIO -------------------------------------------
log "[1/3] pulling ${MODEL_ID} ${VERSION} from ${PROJECT_NAME} …"
isaura pull -i "$REF_LIB" -m "$MODEL_ID" -v "$VERSION" -pn "$PROJECT_NAME" >&2

# --- 2. read/export the precalculations to a CSV ----------------------------
log "[2/3] reading precalculations → $(basename "$REFERENCE") …"
isaura read -i "$REF_LIB" -m "$MODEL_ID" -v "$VERSION" -pn "$PROJECT_NAME" -o "$REFERENCE" >&2

# --- 3. fit eosquality, straight into the store ------------------------------
OUTDIR="$ROOT/output/${REF_BASENAME}"
mkdir -p "$OUTDIR"
ZIP="$OUTDIR/${SNAPSHOT}_domain.zip"
rm -f "$ZIP" "${ZIP%.zip}.log"     # overwrite on re-run

log "[3/3] fitting eosquality (reference + training sets) → ${ZIP} …"
eosquality fit -r "$REFERENCE" -t "$TRAINING" -a "$ZIP" >&2

# Both modalities must be in the file, and a pre-fit on the canonical library records its identity, never a local path.
unzip -l "$ZIP" | grep -q "training_mode/training_sets/metadata.json" \
    || die "the artifacts have no training modality"
unzip -p "$ZIP" reference_mode/shared/metadata.json | grep -q '"library_path": ""' \
    || die "the artifacts record a local library path; fit on the canonical library"

# `fit` writes its log next to the file; output/ must hold the store only.
rm -f "${ZIP%.zip}.log"

log "done. To publish: eosvc upload --path output/${REF_BASENAME}/${SNAPSHOT}_domain.zip"
printf '%s\n' "$ZIP"
