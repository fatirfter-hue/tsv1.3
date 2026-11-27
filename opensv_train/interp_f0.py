"""F0 interpolation utilities ported from DiffSinger."""
from __future__ import annotations

import numpy as np


def interp_f0(f0: np.ndarray, uv: np.ndarray = None):
    """Interpolate unvoiced regions in an F0 contour.

    Returns the interpolated F0 and the unvoiced mask.
    """
    if uv is None:
        uv = f0 == 0
    if uv.all():
        return f0, uv
    # Find voiced indices
    voiced_idx = np.where(~uv)[0]
    if len(voiced_idx) == 0:
        return f0, uv
    # Interpolate
    f0_interp = f0.copy()
    f0_interp[uv] = np.interp(
        np.where(uv)[0], voiced_idx, f0[voiced_idx]
    )
    return f0_interp, uv
