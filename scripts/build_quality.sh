#!/usr/bin/env bash
#
# build_quality.sh — download → fit → store → upload a pre-fitted eosquality
# quantifier for one Ersilia Model Hub model.
#
# Given a model identifier and a version, this script:
#   1. downloads the model's training sets, one <output column>.csv each: its
#      training data record (training_data.json, in its git repository) says
#      which data file, in its eosvc storage, trained which output,
#   2. downloads the model's predictions on the Ersilia reference library from
#      the isaura store, as data/reference/<model>_<version>.csv; a file
#      already there is used as it is, and nothing is downloaded,
#   3. fits eosquality on both, writing the artifacts file
#      output/<ref-library>/<model>_<version>_domain.zip,
#   4. uploads that file to the public store with eosvc (it replaces the file
#      stored for this model and version, if any). UPLOAD=0 skips this step.
#
# That file is what `eosquality run -a` reads; nothing is unzipped. The two
# downloads are the functions of scripts/_fetch.sh.
#
# Usage:
#   scripts/build_quality.sh <model_id> <version>
#   PROJECT_NAME=isaura-private scripts/build_quality.sh eos4e40 v1
#   TRAINING_DIR=path/to/folder scripts/build_quality.sh eos4e40 v1
#   TRAINING_REF=refs/pull/<n>/head scripts/build_quality.sh eos4e40 v1
#   UPLOAD=0 scripts/build_quality.sh eos4e40 v1     # fit only, upload nothing
#
# TRAINING_DIR uses a local folder of <output column>.csv files instead of the
# download (a model whose training sets are not stored yet). FIT_ACCESS=private
# reads a private model's storage. eosvc keeps only the current training data,
# so the record is read at the model's default branch, which must be at
# <version> (the major version of the Release in the model's metadata).
# TRAINING_REF reads the record at another branch, tag or commit, without that
# check: a record still in review, or the current record for an older version.
# A model with no record yet is read from the old layout, one
# <output column>.csv each in model/framework/fit/training_data/, after the
# same version check. Confidential models are refused: the store is public.
#
# Prerequisites:
#   - `isaura`, `eosvc` and `eosquality` on PATH, and access to GitHub
#     (raw.githubusercontent.com) for the training data record
#   - local isaura MinIO engine running (`isaura engine --start`), unless the
#     predictions are already in data/reference/
#   - AWS credentials that can write to the eosvc bucket, unless UPLOAD=0
#   - the reference library, wherever eosquality finds it: `eosquality setup`
#     (~/.eosquality/), ./data/indices/ or EOSQUALITY_REFERENCE_LIBRARY_PATH.
#     Its smiles.csv is the molecule list given to isaura
#
# The model is fitted in a temporary folder and moved into the store only once
# it has passed the checks, so a failed run never touches a stored file. Only
# the zip is kept and uploaded: the fit log names local paths and the store is
# public. All progress goes to stderr; stdout prints only the final zip path.

set -euo pipefail

log() { printf '%s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

# --- args -------------------------------------------------------------------
if [[ $# -ne 2 ]]; then
    die "usage: $(basename "$0") <model_id> <version>  (e.g. eos4e40 v1)"
fi

MODEL_ID="$1"
VERSION="$2"
export PROJECT_NAME="${PROJECT_NAME:-isaura-public}"

# The eosquality naming rule (utils/identifiers.py): model_id =
# eos<digit><3 alnum>, version = 'v' + integer.
[[ "$MODEL_ID" =~ ^eos[0-9][A-Za-z0-9]{3}$ ]] \
    || die "invalid model id '$MODEL_ID' (expected eos<digit><3 alphanumeric>, e.g. eos4e40)"
[[ "$VERSION" =~ ^v[0-9]+$ ]] \
    || die "invalid version '$VERSION' (expected v<integer>, e.g. v1)"

# --- tooling checks ---------------------------------------------------------
command -v eosvc      >/dev/null 2>&1 || die "eosvc not found on PATH (pip install eosvc)"
command -v eosquality >/dev/null 2>&1 || die "eosquality not found on PATH (pip install eosquality)"

# --- constants --------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=scripts/_fetch.sh
source "$SCRIPT_DIR/_fetch.sh"

# A relative TRAINING_DIR is the caller's, so it is resolved before the cd below.
if [[ -n "${TRAINING_DIR:-}" ]]; then
    TRAINING_DIR="$(cd "$TRAINING_DIR" 2>/dev/null && pwd)" \
        || die "TRAINING_DIR is not a folder"
fi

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

# --- work dir (names must parse as [prefix_]<eos_id>_<version>) -------------
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# The predictions are kept between runs (data/ is not in git): 1.35M rows are
# slow to download and do not change for a model version.
REFERENCE="$ROOT/data/reference/${SNAPSHOT}.csv"
TRAINING="$WORK/training_${SNAPSHOT}"

# --- 1. training sets ---------------------------------------------------------
# First, because it takes seconds: the store holds only models whose training
# sets are known, so there are no reference-only fits.
if [[ -n "${TRAINING_DIR:-}" ]]; then
    log "[1/4] training sets of ${MODEL_ID} from $TRAINING_DIR …"
    compgen -G "$TRAINING_DIR/*.csv" >/dev/null \
        || die "no training sets for ${MODEL_ID}: no <output column>.csv in $TRAINING_DIR"
    mkdir -p "$TRAINING"
    cp "$TRAINING_DIR"/*.csv "$TRAINING/"
else
    log "[1/4] downloading the training sets of ${MODEL_ID} (eosvc) …"
    fetch_training "$MODEL_ID" "$VERSION" "$TRAINING" \
        || die "the training sets could not be downloaded (see above)"
fi

# --- 2. reference predictions: isaura cloud → local MinIO → CSV ---------------
if [[ -s "$REFERENCE" ]]; then
    log "[2/4] predictions of ${MODEL_ID} ${VERSION} already in data/reference/, not downloaded"
else
    command -v isaura >/dev/null 2>&1 || die "isaura not found on PATH (pip install the isaura package)"
    log "[2/4] downloading the predictions of ${MODEL_ID} ${VERSION} from ${PROJECT_NAME} …"
    mkdir -p "$(dirname "$REFERENCE")"
    fetch_reference "$MODEL_ID" "$VERSION" "$REF_LIB" "$REFERENCE" \
        || die "the reference predictions could not be downloaded (see above)"
fi

# --- 3. fit eosquality, check the file, then put it in the store -------------
# Fitted in the work dir: a failed fit or check leaves the store untouched.
FITTED="$WORK/${SNAPSHOT}_domain.zip"
log "[3/4] fitting eosquality (reference + training sets) …"
eosquality fit -r "$REFERENCE" -t "$TRAINING" -a "$FITTED" >&2

# Both modalities must be in the file, and a pre-fit on the canonical library
# records its identity, never a local path.
python - "$FITTED" <<'PY' || die "the fitted file is not fit for the store (see above)"
import json, sys, zipfile

with zipfile.ZipFile(sys.argv[1]) as package:
    manifest = json.loads(package.read("manifest.json"))
    shared = json.loads(package.read("reference_mode/shared/metadata.json"))
problems = []
if sorted(manifest["modalities"]) != ["reference", "training"]:
    problems.append(f"modalities are {manifest['modalities']}, not reference + training")
if shared["library_path"]:
    problems.append("a local library path is recorded; fit on the canonical library")
for problem in problems:
    print(f"error: {problem}", file=sys.stderr)
sys.exit(bool(problems))
PY

# Only the zip goes to the store: the fit log stays in the work dir.
OUTDIR="$ROOT/output/${REF_BASENAME}"
mkdir -p "$OUTDIR"
ZIP="$OUTDIR/${SNAPSHOT}_domain.zip"
mv -f "$FITTED" "$ZIP"

# --- 4. upload: only this file, never the whole of output/ --------------------
STORED="output/${REF_BASENAME}/${SNAPSHOT}_domain.zip"
if [[ "${UPLOAD:-1}" == "0" ]]; then
    log "[4/4] not uploaded (UPLOAD=0). To publish: eosvc upload --path $STORED"
else
    log "[4/4] uploading $STORED (eosvc) …"
    eosvc upload --path "$STORED" >&2 \
        || die "the upload failed; the file is in $STORED (eosvc upload --path $STORED)"
fi

log "done."
printf '%s\n' "$ZIP"
