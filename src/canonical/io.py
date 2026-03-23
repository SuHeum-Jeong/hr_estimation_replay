from __future__ import annotations

import json
import numpy as np

from src.canonical.schema import WindowedSampleSet


def save_windowed_samples(path: str, samples: WindowedSampleSet) -> None:
    np.savez_compressed(
        path,
        dataset_name=np.array(samples.dataset_name),
        subject_id=np.array(samples.subject_id),
        session_id=np.array(samples.session_id),
        ppg=samples.ppg.astype(np.float32),
        acc=samples.acc.astype(np.float32),
        hr=samples.hr.astype(np.float32),
        fs=np.array(samples.fs, dtype=np.float32),
        window_sec=np.array(samples.window_sec, dtype=np.float32),
        stride_sec=np.array(samples.stride_sec, dtype=np.float32),
        meta=np.array(json.dumps(samples.meta), dtype=object),
    )


def load_windowed_samples(path: str) -> WindowedSampleSet:
    z = np.load(path, allow_pickle=True)

    return WindowedSampleSet(
        dataset_name=str(z["dataset_name"]),
        subject_id=str(z["subject_id"]),
        session_id=str(z["session_id"]),
        ppg=z["ppg"],
        acc=z["acc"],
        hr=z["hr"],
        fs=float(z["fs"]),
        window_sec=float(z["window_sec"]),
        stride_sec=float(z["stride_sec"]),
        meta=json.loads(str(z["meta"])),
    )