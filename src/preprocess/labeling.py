from __future__ import annotations

import numpy as np


def compute_window_labels_from_hr(
    hr: np.ndarray,
    fs_hr: float,
    ppg_window_indices: np.ndarray,
    fs_ppg: float,
    agg: str = "mean",
) -> np.ndarray:
    """
    hr: [T_hr]
    ppg_window_indices: [N, 2] in ppg sample index
    returns: [N]
    """
    if hr is None:
        raise ValueError("hr is None")
    if fs_hr <= 0 or fs_ppg <= 0:
        raise ValueError("Sampling rates must be positive.")

    hr = np.asarray(hr, dtype=np.float32).reshape(-1)
    labels = []

    for start_ppg, end_ppg in ppg_window_indices:
        start_sec = start_ppg / fs_ppg
        end_sec = end_ppg / fs_ppg

        start_hr = int(np.floor(start_sec * fs_hr))
        end_hr = int(np.ceil(end_sec * fs_hr))

        start_hr = max(0, start_hr)
        end_hr = min(len(hr), end_hr)

        if end_hr <= start_hr:
            labels.append(np.nan)
            continue

        segment = hr[start_hr:end_hr]

        if len(segment) == 0:
            labels.append(np.nan)
        elif agg == "mean":
            labels.append(float(np.mean(segment)))
        elif agg == "median":
            labels.append(float(np.median(segment)))
        else:
            raise ValueError(f"Unsupported agg: {agg}")

    return np.asarray(labels, dtype=np.float32)