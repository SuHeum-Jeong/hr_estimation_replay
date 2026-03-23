from __future__ import annotations

import pickle
from pathlib import Path
import numpy as np

from src.datasets.windowed_dataset import concat_sample_sets
from src.utils.splits import list_available_subject_files


def subject_str_to_int(subject_ids):
    out = []
    for sid in subject_ids:
        out.append(int(str(sid).replace("S", "")))
    return np.asarray(out, dtype=np.int64)


def main():
    canonical_dir = "data/canonical/ppg_dalia"
    output_dir = Path("data/kid_ppg_format")
    output_dir.mkdir(parents=True, exist_ok=True)

    subject_ids = list_available_subject_files(canonical_dir)
    all_paths = [f"{canonical_dir}/{sid}.npz" for sid in subject_ids]

    ds = concat_sample_sets(all_paths)

    # 현재 canonical:
    # ppg = [N, 512, 1]  (64 Hz, 8 sec)
    # acc = [N, 512, 3]
    #
    # KID-PPG 기대:
    # [N, 4, 256]  (32 Hz, 8 sec)
    #
    # 따라서 시간축을 ::2로 downsample
    ppg = ds["ppg"][:, ::2, :]   # [N, 256, 1]
    acc = ds["acc"][:, ::2, :]   # [N, 256, 3]

    # [N, 256, 1] -> [N, 1, 256]
    ppg = np.transpose(ppg, (0, 2, 1)).astype(np.float32)

    # [N, 256, 3] -> [N, 3, 256]
    acc = np.transpose(acc, (0, 2, 1)).astype(np.float32)

    # concat -> [N, 4, 256]
    X = np.concatenate([ppg, acc], axis=1).astype(np.float32)

    y = ds["hr"].astype(np.float32)
    groups = subject_str_to_int(ds["subject_id"])
    activity = np.zeros(len(y), dtype=np.int64)

    out = {
        "X": X,
        "y": y,
        "groups": groups,
        "activity": activity,
    }

    save_path = output_dir / "all.pkl"
    with open(save_path, "wb") as f:
        pickle.dump(out, f)

    print("Saved:", save_path)
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("groups shape:", groups.shape)
    print("activity shape:", activity.shape)
    print("Unique groups:", np.unique(groups))


if __name__ == "__main__":
    main()