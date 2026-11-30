#!/usr/bin/env bash
# Fit + run every model present in data/examples/reference/ against every
# matching 1000-molecule query in data/examples/query/, using every quality
# score. A model with training sets in
# data/examples/training/training_<eos>_v1/ also gets the training scores
# (and the reference scores then cover only its selected training columns).
#
# Produces, in data/examples/ (or $OUT_DIR):
#   artifacts/<eos>_v1_domain.zip                        per-model fit artifacts (one file)
#   scores/scores_<dataset>_<eos>_v1.csv                 per-(model, dataset) scores
#   scores/scores_<dataset>_<eos>_v1.training_details.csv   (with training sets)
#   scores/scores_<dataset>_<eos>_v1.reference_details.csv  (per-column typicality, extremity)
#
# The examples live entirely under data/; output/ is kept for the store of
# pre-fitted Ersilia Model Hub models (scripts/build_quality.sh).
#
# Auto-discovers both the model list and the per-model query list — no
# hardcoded MODELS / DATASETS arrays. To skip a model, remove its fit
# corpus from data/examples/reference/. To skip a dataset for a model, remove
# the corresponding *_1000_<eos>_v1.csv file from data/examples/query/.

set -eu

cd "$(dirname "$0")/.."

EXAMPLES="data/examples"
OUT_DIR="${OUT_DIR:-$EXAMPLES}"

mkdir -p "$OUT_DIR/artifacts" "$OUT_DIR/scores"

shopt -s nullglob
FIT_FILES=("$EXAMPLES"/reference/emh_paper_*_v1.csv)
shopt -u nullglob

if [ ${#FIT_FILES[@]} -eq 0 ]; then
    echo "no fit corpora found under $EXAMPLES/reference/emh_paper_*_v1.csv" >&2
    exit 1
fi

for FIT_INPUT in "${FIT_FILES[@]}"; do
    BASENAME="${FIT_INPUT##*/}"           # emh_paper_eos4e40_v1.csv
    STRIPPED="${BASENAME#emh_paper_}"     # eos4e40_v1.csv
    EOS="${STRIPPED%_v1.csv}"             # eos4e40

    ARTIFACTS="$OUT_DIR/artifacts/${EOS}_v1_domain.zip"
    TRAINING="$EXAMPLES/training/training_${EOS}_v1"
    rm -f "$ARTIFACTS"
    if [ -d "$TRAINING" ]; then
        echo "==> [$EOS] eosquality fit (reference + training sets) → $ARTIFACTS"
        eosquality fit -r "$FIT_INPUT" -t "$TRAINING" -a "$ARTIFACTS"
    else
        echo "==> [$EOS] eosquality fit (reference) → $ARTIFACTS"
        eosquality fit -r "$FIT_INPUT" -a "$ARTIFACTS"
    fi

    shopt -s nullglob
    QUERY_FILES=("$EXAMPLES"/query/*_1000_"${EOS}"_v1.csv)
    shopt -u nullglob

    if [ ${#QUERY_FILES[@]} -eq 0 ]; then
        echo "==> [$EOS] no 1000-mol queries at $EXAMPLES/query/*_1000_${EOS}_v1.csv"
        continue
    fi

    for QUERY_INPUT in "${QUERY_FILES[@]}"; do
        QBASE="${QUERY_INPUT##*/}"                  # drugs_1000_eos4e40_v1.csv
        DATASET="${QBASE%_${EOS}_v1.csv}"           # drugs_1000
        OUTPUT="$OUT_DIR/scores/scores_${DATASET}_${EOS}_v1.csv"

        echo "==> [$EOS] eosquality run ($DATASET) → $OUTPUT"
        rm -f "$OUTPUT" "${OUTPUT%.csv}.training_details.csv" \
            "${OUTPUT%.csv}.reference_details.csv"
        eosquality run \
            -i "$QUERY_INPUT" \
            -a "$ARTIFACTS" \
            -o "$OUTPUT" \
            --details
    done
done

echo "==> done. score CSVs in $OUT_DIR/scores/."
