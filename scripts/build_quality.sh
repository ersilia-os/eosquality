#!/usr/bin/env bash
#
# build_quality.sh — pull → fit → compress → store a pre-fitted eosquality
# quantifier for one Ersilia Model Hub model.
#
# Given a model identifier and a version, this script:
#   1. pulls the model's precalculations from the isaura store (cloud → local)
#      using the Ersilia reference library as the molecule set,
#   2. exports them to a CSV (the model's reference predictions),
#   3. fits eosquality on them, with the training modality when
#      data/training/training_<model>_<version>/ exists,
#   4. compresses the artifacts folder into
#      output/<ref-library>/<model>_<version>_quality.zip
#
# The zip holds one top-level folder, <model>_<version>/, which is the
# artifacts folder as `eosquality fit` writes it; after unzipping it is used
# directly as `eosquality run -a <model>_<version>`.
#
# Usage:
#   scripts/build_quality.sh <model_id> <version>
#   PROJECT_NAME=isaura-private scripts/build_quality.sh eos4e40 v1
#
# Prerequisites:
#   - `isaura`, `eosquality` and `zip` on PATH
#   - local isaura MinIO engine running (`isaura engine --start`)
#   - the library: data/libraries/<ref-library>.csv and
#     data/indices/<ref-library>/ (`eosvc download --path data/libraries/`,
#     `eosvc download --path data/indices/`)
#
# The fit log is not part of the zip (it names local paths). Nothing is
# uploaded. All progress goes to stderr; stdout prints only the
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
command -v zip        >/dev/null 2>&1 || die "zip not found on PATH"

# --- constants --------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# The library is resolved from ./data/indices/ relative to the working folder.
cd "$ROOT"

REF_BASENAME="ersilia_reference_library_v0"
REF_LIB="$ROOT/data/libraries/${REF_BASENAME}.csv"
[[ -f "$REF_LIB" ]] || die "reference library not found: $REF_LIB"
[[ -d "$ROOT/data/indices/${REF_BASENAME}" ]] \
    || die "library folder not found: data/indices/${REF_BASENAME} (eosvc download --path data/indices/)"

SNAPSHOT="${MODEL_ID}_${VERSION}"
TRAINING="$ROOT/data/training/training_${SNAPSHOT}"

# --- work dir (names must parse as [prefix_]<eos_id>_<version>) -------------
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

REFERENCE="$WORK/${SNAPSHOT}.csv"
ARTIFACTS="$WORK/${SNAPSHOT}"

# --- 1. pull: cloud → local MinIO -------------------------------------------
log "[1/4] pulling ${MODEL_ID} ${VERSION} from ${PROJECT_NAME} …"
isaura pull -i "$REF_LIB" -m "$MODEL_ID" -v "$VERSION" -pn "$PROJECT_NAME" >&2

# --- 2. read/export the precalculations to a CSV ----------------------------
log "[2/4] reading precalculations → $(basename "$REFERENCE") …"
isaura read -i "$REF_LIB" -m "$MODEL_ID" -v "$VERSION" -pn "$PROJECT_NAME" -o "$REFERENCE" >&2

# --- 3. fit eosquality ------------------------------------------------------
if [[ -d "$TRAINING" ]]; then
    log "[3/4] fitting eosquality (reference + training sets) …"
    eosquality fit -r "$REFERENCE" -t "$TRAINING" -a "$ARTIFACTS" >&2
else
    log "[3/4] fitting eosquality (reference; no data/training/training_${SNAPSHOT}/) …"
    eosquality fit -r "$REFERENCE" -a "$ARTIFACTS" >&2
fi

# --- 4. compress + store ----------------------------------------------------
OUTDIR="$ROOT/output/${REF_BASENAME}"
mkdir -p "$OUTDIR"
ZIP="$OUTDIR/${SNAPSHOT}_quality.zip"

log "[4/4] compressing → ${ZIP} …"
rm -f "$ZIP"                       # overwrite on re-run (zip would otherwise append)
# A pre-fit on the canonical library records its identity, never a local path.
grep -q '"library_path": ""' "$ARTIFACTS/reference_mode/shared/metadata.json" \
    || die "the artifacts record a local library path; fit on the canonical library"
# Same fit, same zip: fixed file times, sorted entries, no extra attributes.
find "$ARTIFACTS" -exec touch -t 198001010000 {} +
( cd "$WORK" && find "$SNAPSHOT" -type f | LC_ALL=C sort | TZ=UTC zip -X -q "$ZIP" -@ )

log "done. To publish: eosvc upload --path output/${REF_BASENAME}/${SNAPSHOT}_quality.zip"
printf '%s\n' "$ZIP"
