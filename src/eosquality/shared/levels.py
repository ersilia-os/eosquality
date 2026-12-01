"""The 16-bit grid of the scaled reference (pure numpy).

The scaled reference is snapped to this grid once, at fit, and saved on it
(``shared/reference_scaled.npz``): two bytes per value keep a ``_pct`` score
within about 0.0001 of the unsnapped one. Every reference score is fitted on
the snapped values, so a calibration table rebuilt from the saved matrix (a
column subset at run time) is the one the fit would have built.
"""

from __future__ import annotations

import numpy as np

#: Largest level: a scaled value ``x`` in ``[-1, 1]`` is ``round(x * MAX_LEVEL)``.
MAX_LEVEL = 32767
#: Level of a missing (NaN) value.
NAN_LEVEL = -32768


def quantize(scaled: np.ndarray) -> np.ndarray:
    """Scaled values as int16 levels.

    Values beyond ``[-1, 1]`` go to the nearest end: typicality and extremity
    both saturate there, so nothing they read is lost.

    Parameters
    ----------
    scaled : numpy.ndarray
        eosframes-scaled values; NaN is kept as :data:`NAN_LEVEL`.

    Returns
    -------
    numpy.ndarray
        int16 array of the same shape.
    """
    scaled = np.asarray(scaled, dtype=np.float64)
    levels = np.round(np.clip(np.nan_to_num(scaled), -1.0, 1.0) * MAX_LEVEL)
    return np.where(np.isnan(scaled), NAN_LEVEL, levels).astype(np.int16)


def dequantize(levels: np.ndarray) -> np.ndarray:
    """Scaled values of int16 levels (the inverse of :func:`quantize`).

    Parameters
    ----------
    levels : numpy.ndarray
        int16 levels.

    Returns
    -------
    numpy.ndarray
        float64 values in ``[-1, 1]``; NaN where the level is :data:`NAN_LEVEL`.
    """
    levels = np.asarray(levels)
    scaled = levels.astype(np.float64) / MAX_LEVEL
    scaled[levels == NAN_LEVEL] = np.nan
    return scaled


def snap(scaled: np.ndarray) -> np.ndarray:
    """Scaled values moved to the nearest level of the grid.

    Parameters
    ----------
    scaled : numpy.ndarray
        eosframes-scaled values.

    Returns
    -------
    numpy.ndarray
        float64 array of the same shape.
    """
    return dequantize(quantize(scaled))
