from __future__ import annotations

import numpy as np

from src.datasets.ppg_dalia_reader import PPGDaliaReader
from src.preprocess.resample import resample_signal
from src.preprocess.windowing import make_windows
from src.preprocess.labeling import compute_window_labels_from_hr


def main():
    reader = PPGDaliaReader("data/raw/PPG_DaLiA")
    session = reader.load_session("S1")

    print("=== Original Session Info ===")
    print("PPG shape:", session.ppg.shape, "fs_ppg:", session.fs_ppg)
    print("ACC shape:", session.acc.shape if session.acc is not None else None, "fs_acc:", session.fs_acc)
    print("HR shape:", session.hr.shape if session.hr is not None else None, "fs_hr:", session.fs_hr)

    target_fs = session.fs_ppg

    acc_resampled = None
    if session.acc is not None:
        acc_resampled = resample_signal(session.acc, session.fs_acc, target_fs)

    print("\n=== After Resampling ===")
    print("PPG shape:", session.ppg.shape)
    print("ACC resampled shape:", acc_resampled.shape if acc_resampled is not None else None)

    window_sec = 8.0
    stride_sec = 2.0

    ppg_windows, ppg_indices = make_windows(session.ppg, target_fs, window_sec, stride_sec)
    print("\n=== Windowing ===")
    print("PPG windows shape:", ppg_windows.shape)
    print("PPG window indices shape:", ppg_indices.shape)

    acc_windows = None
    if acc_resampled is not None:
        acc_windows, acc_indices = make_windows(acc_resampled, target_fs, window_sec, stride_sec)
        print("ACC windows shape:", acc_windows.shape)
        print("ACC indices shape:", acc_indices.shape)

        if not np.array_equal(ppg_indices, acc_indices):
            raise RuntimeError("PPG and ACC window indices do not match after resampling.")

    hr_labels = None
    if session.hr is not None:
        hr_labels = compute_window_labels_from_hr(
            hr=session.hr,
            fs_hr=session.fs_hr,
            ppg_window_indices=ppg_indices,
            fs_ppg=target_fs,
            agg="mean",
        )

        print("\n=== HR Labels ===")
        print("HR labels shape:", hr_labels.shape)
        print("First 10 HR labels:", hr_labels[:10])

        valid_mask = ~np.isnan(hr_labels)
        print("Valid HR labels:", valid_mask.sum(), "/", len(hr_labels))

    print("\n=== Sample Check ===")
    print("First PPG window shape:", ppg_windows[0].shape)
    if acc_windows is not None:
        print("First ACC window shape:", acc_windows[0].shape)
    if hr_labels is not None:
        print("First HR label:", hr_labels[0])


if __name__ == "__main__":
    main()