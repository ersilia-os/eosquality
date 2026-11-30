"""Constants shared by the two training kNN scores (Tanimoto and physchem)."""

from __future__ import annotations

from eosquality.scores._calibration import AGGREGATE_QUANTILE

# Quantile across output columns for the whole-model value (the column
# analogue of the Q66 aggregate typicality and extremity use over features).
SUMMARY_QUANTILE = AGGREGATE_QUANTILE
# Nearest training neighbours averaged per (molecule, column), for the Morgan
# and the physchem distance alike. Capped by the column's size.
K_NEIGHBORS = 5
