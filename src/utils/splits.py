from __future__ import annotations

from pathlib import Path


def list_available_subject_files(canonical_dir: str) -> list[str]:
    paths = sorted(Path(canonical_dir).glob("S*.npz"))
    return [p.stem for p in paths]


def make_loso_split(subject_ids: list[str], test_subject: str) -> tuple[list[str], list[str]]:
    if test_subject not in subject_ids:
        raise ValueError(f"test_subject {test_subject} not found in subject_ids")

    train_subjects = [s for s in subject_ids if s != test_subject]
    test_subjects = [test_subject]
    return train_subjects, test_subjects