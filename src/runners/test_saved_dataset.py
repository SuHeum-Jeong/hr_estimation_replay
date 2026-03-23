from __future__ import annotations

from src.canonical.io import load_windowed_samples


def main():
    path = "data/canonical/ppg_dalia/S1.npz"
    ds = load_windowed_samples(path)

    print("dataset_name:", ds.dataset_name)
    print("subject_id:", ds.subject_id)
    print("session_id:", ds.session_id)

    print("ppg shape:", ds.ppg.shape)
    print("acc shape:", ds.acc.shape)
    print("hr shape:", ds.hr.shape)

    print("fs:", ds.fs)
    print("window_sec:", ds.window_sec)
    print("stride_sec:", ds.stride_sec)

    print("First HR:", ds.hr[0])
    print("Meta:", ds.meta)


if __name__ == "__main__":
    main()