from __future__ import annotations

import numpy as np

from src.canonical.io import load_windowed_samples
from src.utils.splits import list_available_subject_files, make_loso_split


def concat_sample_sets(paths: list[str]):
    ppg_list = []
    acc_list = []
    hr_list = []
    subject_list = []

    fs = None
    window_sec = None
    stride_sec = None

    for path in paths:
        ds = load_windowed_samples(path)

        if fs is None:
            fs = ds.fs
            window_sec = ds.window_sec
            stride_sec = ds.stride_sec
        else:
            if ds.fs != fs or ds.window_sec != window_sec or ds.stride_sec != stride_sec:
                raise RuntimeError("Inconsistent dataset configuration across subjects.")

        ppg_list.append(ds.ppg)
        acc_list.append(ds.acc)
        hr_list.append(ds.hr)
        subject_list.append(np.array([ds.subject_id] * len(ds.hr), dtype=object))

    return {
        "ppg": np.concatenate(ppg_list, axis=0),
        "acc": np.concatenate(acc_list, axis=0),
        "hr": np.concatenate(hr_list, axis=0),
        "subject_id": np.concatenate(subject_list, axis=0),
        "fs": fs,
        "window_sec": window_sec,
        "stride_sec": stride_sec,
    }


def main():
    canonical_dir = "data/canonical/ppg_dalia"
    subject_ids = list_available_subject_files(canonical_dir)

    print("Available subject files:", subject_ids)
    print("Num subjects:", len(subject_ids))

    test_subject = "S1"
    train_subjects, test_subjects = make_loso_split(subject_ids, test_subject)

    print("\n=== LOSO Split ===")
    print("Train subjects:", train_subjects)
    print("Test subjects:", test_subjects)

    train_paths = [f"{canonical_dir}/{sid}.npz" for sid in train_subjects]
    test_paths = [f"{canonical_dir}/{sid}.npz" for sid in test_subjects]

    train_ds = concat_sample_sets(train_paths)
    test_ds = concat_sample_sets(test_paths)

    print("\n=== Train Dataset ===")
    print("PPG shape:", train_ds["ppg"].shape)
    print("ACC shape:", train_ds["acc"].shape)
    print("HR shape:", train_ds["hr"].shape)
    print("Unique train subjects:", sorted(set(train_ds["subject_id"])))

    print("\n=== Test Dataset ===")
    print("PPG shape:", test_ds["ppg"].shape)
    print("ACC shape:", test_ds["acc"].shape)
    print("HR shape:", test_ds["hr"].shape)
    print("Unique test subjects:", sorted(set(test_ds["subject_id"])))

    print("\n=== Config ===")
    print("fs:", train_ds["fs"])
    print("window_sec:", train_ds["window_sec"])
    print("stride_sec:", train_ds["stride_sec"])


if __name__ == "__main__":
    main()