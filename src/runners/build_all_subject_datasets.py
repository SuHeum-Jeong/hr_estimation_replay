from __future__ import annotations

from pathlib import Path
import numpy as np

from src.datasets.ppg_dalia_reader import PPGDaliaReader
from src.preprocess.resample import resample_signal
from src.preprocess.windowing import make_windows
from src.preprocess.labeling import compute_window_labels_from_hr
from src.canonical.schema import WindowedSampleSet
from src.canonical.io import save_windowed_samples


def build_subject_sample_set(reader: PPGDaliaReader, subject_id: str) -> WindowedSampleSet:
    session = reader.load_session(subject_id)

    target_fs = session.fs_ppg
    window_sec = 8.0
    stride_sec = 2.0

    if session.acc is None:
        raise RuntimeError(f"{subject_id}: ACC is required but missing.")
    if session.hr is None:
        raise RuntimeError(f"{subject_id}: HR label is required but missing.")

    acc_resampled = resample_signal(session.acc, session.fs_acc, target_fs)

    ppg_windows, ppg_indices = make_windows(session.ppg, target_fs, window_sec, stride_sec)
    acc_windows, acc_indices = make_windows(acc_resampled, target_fs, window_sec, stride_sec)

    if not np.array_equal(ppg_indices, acc_indices):
        raise RuntimeError(f"{subject_id}: PPG and ACC window indices do not match.")

    hr_labels = compute_window_labels_from_hr(
        hr=session.hr,
        fs_hr=session.fs_hr,
        ppg_window_indices=ppg_indices,
        fs_ppg=target_fs,
        agg="mean",
    )

    valid_mask = ~np.isnan(hr_labels)

    return WindowedSampleSet(
        dataset_name=session.dataset_name,
        subject_id=session.subject_id,
        session_id=session.session_id,
        ppg=ppg_windows[valid_mask],
        acc=acc_windows[valid_mask],
        hr=hr_labels[valid_mask],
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


def main():
    dataset_root = "data/raw/PPG_DaLiA"
    output_dir = Path("data/canonical/ppg_dalia")
    output_dir.mkdir(parents=True, exist_ok=True)

    reader = PPGDaliaReader(dataset_root)
    sessions = reader.list_sessions()

    print("Found sessions:", sessions)
    print("Num sessions:", len(sessions))

    summary = []

    for subject_id in sessions:
        print(f"\n=== Building {subject_id} ===")
        sample_set = build_subject_sample_set(reader, subject_id)

        save_path = output_dir / f"{subject_id}.npz"
        save_windowed_samples(str(save_path), sample_set)

        num_samples = len(sample_set.hr)
        print(f"Saved: {save_path}")
        print(f"Valid samples: {num_samples}")

        summary.append((subject_id, num_samples))

    print("\n=== Summary ===")
    total = 0
    for subject_id, n in summary:
        print(f"{subject_id}: {n}")
        total += n
    print("Total valid samples:", total)


if __name__ == "__main__":
    main()