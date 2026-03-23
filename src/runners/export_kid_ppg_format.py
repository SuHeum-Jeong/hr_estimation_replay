from __future__ import annotations

import pickle
from pathlib import Path

from src.datasets.windowed_dataset import concat_sample_sets
from src.utils.splits import list_available_subject_files, make_loso_split
from src.adapters.kid_ppg.adapter import convert_to_kid_ppg_format


def main():
    canonical_dir = "data/canonical/ppg_dalia"
    output_dir = Path("data/kid_ppg_format")
    output_dir.mkdir(parents=True, exist_ok=True)

    subject_ids = list_available_subject_files(canonical_dir)

    test_subject = "S1"
    train_subjects, test_subjects = make_loso_split(subject_ids, test_subject)

    train_paths = [f"{canonical_dir}/{sid}.npz" for sid in train_subjects]
    test_paths = [f"{canonical_dir}/{sid}.npz" for sid in test_subjects]

    train_dict = concat_sample_sets(train_paths)
    test_dict = concat_sample_sets(test_paths)

    train_kid = convert_to_kid_ppg_format(train_dict)
    test_kid = convert_to_kid_ppg_format(test_dict)

    with open(output_dir / "train.pkl", "wb") as f:
        pickle.dump(train_kid, f)

    with open(output_dir / "test.pkl", "wb") as f:
        pickle.dump(test_kid, f)

    print("Saved:")
    print(output_dir / "train.pkl")
    print(output_dir / "test.pkl")


if __name__ == "__main__":
    main()