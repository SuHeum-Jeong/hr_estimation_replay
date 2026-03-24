# src/runners/test_kid_ppg_preprocessed_reader.py
from src.datasets.kid_ppg_preprocessed_reader import KidPPGPreprocessedReader


def main():
    reader = KidPPGPreprocessedReader(
        "./data/slimmed_dalia_aligned_prefiltered_80000.pkl"
    )
    ds = reader.load()

    print("X:", ds.X.shape)
    print("y:", ds.y.shape)
    print("groups:", ds.groups.shape)
    print("act:", ds.act.shape)
    print("num subjects:", len(set(ds.groups.tolist())))
    print("subjects:", sorted(set(ds.groups.tolist())))


if __name__ == "__main__":
    main()