from __future__ import annotations

from pathlib import Path
import numpy as np

from src.datasets.ppg_dalia_reader import PPGDaliaReader
from src.preprocess.resample import resample_signal
from src.preprocess.windowing import make_windows
from src.preprocess.labeling import compute_window_labels_from_hr
from src.canonical.schema import WindowedSampleSet
from src.canonical.io import save_windowed_samples


def main():
    subject_id = "S1"
    dataset_root = "data/raw/PPG_DaLiA"
    output_dir = Path("data/canonical/ppg_dalia")
    output_dir.mkdir(parents=True, exist_ok=True)

    reader = PPGDaliaReader(dataset_root)
    session = reader.load_session(subject_id)

    target_fs = session.fs_ppg
    window_sec = 8.0
    stride_sec = 2.0

    acc_resampled = None
    if session.acc is not None:
        acc_resampled = resample_signal(session.acc, session.fs_acc, target_fs)

    ppg_windows, ppg_indices = make_windows(session.ppg, target_fs, window_sec, stride_sec)

    if acc_resampled is None:
        raise RuntimeError("ACC is required for current pipeline, but session.acc is None.")

    acc_windows, acc_indices = make_windows(acc_resampled, target_fs, window_sec, stride_sec)

    if not np.array_equal(ppg_indices, acc_indices):
        raise RuntimeError("PPG and ACC window indices do not match.")

    hr_labels = compute_window_labels_from_hr(
        hr=session.hr,
        fs_hr=session.fs_hr,
        ppg_window_indices=ppg_indices,
        fs_ppg=target_fs,
        agg="mean",
    )

    valid_mask = ~np.isnan(hr_labels)

    ppg_valid = ppg_windows[valid_mask]
    acc_valid = acc_windows[valid_mask]
    hr_valid = hr_labels[valid_mask]

    print("=== Before Filtering ===")
    print("PPG windows:", ppg_windows.shape)
    print("ACC windows:", acc_windows.shape)
    print("HR labels:", hr_labels.shape)

    print("\n=== After Filtering ===")
    print("Valid PPG windows:", ppg_valid.shape)
    print("Valid ACC windows:", acc_valid.shape)
    print("Valid HR labels:", hr_valid.shape)

    sample_set = WindowedSampleSet(
        dataset_name=session.dataset_name,
        subject_id=session.subject_id,
        session_id=session.session_id,
        ppg=ppg_valid,
        acc=acc_valid,
        hr=hr_valid,
        fs=target_fs,
        window_sec=window_sec,
        stride_sec=stride_sec,
        meta={
            "source_file": session.meta["source_file"] if session.meta else None,
            "num_total_windows": int(len(ppg_windows)),
            "num_valid_windows": int(valid_mask.sum()),
            "hr_agg": "mean",
            "acc_resampled_from": float(session.fs_acc) if session.fs_acc is not None else None,
            "target_fs": float(target_fs),
        },
    )

    save_path = output_dir / f"{subject_id}.npz"
    save_windowed_samples(str(save_path), sample_set)

    print("\nSaved to:", save_path)


if __name__ == "__main__":
    main()