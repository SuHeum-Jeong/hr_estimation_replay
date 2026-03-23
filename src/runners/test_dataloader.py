from __future__ import annotations

from torch.utils.data import DataLoader

from src.datasets.windowed_dataset import concat_sample_sets, PPGWindowDataset
from src.utils.splits import list_available_subject_files, make_loso_split


def main():
    canonical_dir = "data/canonical/ppg_dalia"
    subject_ids = list_available_subject_files(canonical_dir)

    test_subject = "S1"
    train_subjects, test_subjects = make_loso_split(subject_ids, test_subject)

    train_paths = [f"{canonical_dir}/{sid}.npz" for sid in train_subjects]
    test_paths = [f"{canonical_dir}/{sid}.npz" for sid in test_subjects]

    train_dict = concat_sample_sets(train_paths)
    test_dict = concat_sample_sets(test_paths)

    train_dataset = PPGWindowDataset(
        train_dict,
        use_acc=True,
        ppg_channel_first=False,
        acc_channel_first=False,
    )

    test_dataset = PPGWindowDataset(
        test_dict,
        use_acc=True,
        ppg_channel_first=False,
        acc_channel_first=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
    )

    print("Train dataset size:", len(train_dataset))
    print("Test dataset size:", len(test_dataset))

    batch = next(iter(train_loader))

    print("\n=== Batch Check ===")
    print("PPG batch shape:", batch["ppg"].shape)
    print("ACC batch shape:", batch["acc"].shape)
    print("HR batch shape:", batch["hr"].shape)
    print("First 5 HR:", batch["hr"][:5])
    print("First 5 subject ids:", batch["subject_id"][:5])


if __name__ == "__main__":
    main()