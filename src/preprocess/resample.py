from __future__ import annotations

import math
import numpy as np
from scipy.signal import resample_poly


def resample_signal(x: np.ndarray, orig_fs: float, target_fs: float) -> np.ndarray:
    """
    x: shape [T] or [T, C]
    return: resampled array with same ndim
    """
    if orig_fs <= 0 or target_fs <= 0:
        raise ValueError("Sampling rates must be positive.")

    if np.isclose(orig_fs, target_fs):
        return x.copy()

    x = np.asarray(x, dtype=np.float32)

    gcd = math.gcd(int(round(orig_fs * 1000)), int(round(target_fs * 1000)))
    up = int(round(target_fs * 1000)) // gcd
    down = int(round(orig_fs * 1000)) // gcd

    if x.ndim == 1:
        return resample_poly(x, up, down).astype(np.float32)

    if x.ndim == 2:
        channels = []
        for c in range(x.shape[1]):
            channels.append(resample_poly(x[:, c], up, down))
        return np.stack(channels, axis=1).astype(np.float32)

    raise ValueError(f"Unsupported ndim: {x.ndim}")