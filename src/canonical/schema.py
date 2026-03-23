from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class WindowedSampleSet:
    dataset_name: str
    subject_id: str
    session_id: str

    ppg: np.ndarray      # [N, L, C_ppg]
    acc: np.ndarray      # [N, L, C_acc]
    hr: np.ndarray       # [N]

    fs: float
    window_sec: float
    stride_sec: float

    meta: dict