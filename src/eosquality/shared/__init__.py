"""Shared fit state of the reference modality: schema, eosframes scaler, metadata.

Every reference score depends on it. ``fit.fit_shared`` computes it once from
the reference predictions, ``io`` saves and loads it, and ``state`` holds the
:class:`~eosquality.shared.state.SharedFitState` dataclass. Import from those
modules: this package imports nothing, so that loading a model does not pay
for the fit-time dependencies (SciPy, eosframes).
"""
