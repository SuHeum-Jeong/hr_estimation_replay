from __future__ import annotations

import numpy as np


def make_windows(x: np.ndarray, fs: float, window_sec: float, stride_sec: float):
    """
    x: [T] or [T, C]
    returns:
        windows: [N, L] or [N, L, C]
        indices: [N, 2]  (start_idx, end_idx)
    """
    if fs <= 0:
        raise ValueError("fs must be positive.")
    if window_sec <= 0 or stride_sec <= 0:
        raise ValueError("window_sec and stride_sec must be positive.")

    x = np.asarray(x)
    win = int(round(window_sec * fs))
    stride = int(round(stride_sec * fs))

    if len(x) < win:
        raise ValueError("Signal shorter than one window.")

    windows = []
    indices = []

    for start in range(0, len(x) - win + 1, stride):
        end = start + win
        windows.append(x[start:end])
        indices.append((start, end))

    return np.stack(windows), np.asarray(indices, dtype=np.int64)