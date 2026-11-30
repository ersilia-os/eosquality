"""The score classes of both modalities, by component name.

The one place that maps a component name (``_registry.SCORE_ORDER`` /
``TRAINING_ORDER``) to its class. It imports every score module, hence RDKit
and FPSim2: the names, orders and public score names live in ``_registry.py``
so that the CLI can read them without paying for these imports.
"""

from __future__ import annotations

from eosquality._registry import SCORE_ORDER, TRAINING_ORDER
from eosquality.scores.extremity import Extremity
from eosquality.scores.reference_match import ReferenceMatch
from eosquality.scores.training_distance import TrainingDistance
from eosquality.scores.training_match import TrainingMatch
from eosquality.scores.training_physchem import TrainingPhyschem
from eosquality.scores.typicality import Typicality

REFERENCE_CLASSES = {cls.NAME: cls for cls in (Typicality, Extremity, ReferenceMatch)}
TRAINING_CLASSES = {
    cls.NAME: cls for cls in (TrainingDistance, TrainingPhyschem, TrainingMatch)
}

# A score added to the registry without its class (or the reverse) fails here,
# at import, rather than as a missing score at run time.
if list(REFERENCE_CLASSES) != list(SCORE_ORDER):
    raise RuntimeError("REFERENCE_CLASSES and _registry.SCORE_ORDER disagree.")
if list(TRAINING_CLASSES) != list(TRAINING_ORDER):
    raise RuntimeError("TRAINING_CLASSES and _registry.TRAINING_ORDER disagree.")
