from src.datasets.ppg_dalia_reader import PPGDaliaReader


def main():
    reader = PPGDaliaReader("data/raw/PPG_DaLiA")
    sessions = reader.list_sessions()

    print("Found sessions:", sessions[:5])
    print("Num sessions:", len(sessions))

    if not sessions:
        print("No sessions found.")
        return

    sample = reader.load_session(sessions[0])

    print("dataset_name:", sample.dataset_name)
    print("subject_id:", sample.subject_id)
    print("session_id:", sample.session_id)
    print("ppg shape:", sample.ppg.shape)
    print("fs_ppg:", sample.fs_ppg)

    if sample.acc is not None:
        print("acc shape:", sample.acc.shape)
        print("fs_acc:", sample.fs_acc)

    if sample.ecg is not None:
        print("ecg shape:", sample.ecg.shape)
        print("fs_ecg:", sample.fs_ecg)

    if sample.hr is not None:
        print("hr shape:", sample.hr.shape)
        print("fs_hr:", sample.fs_hr)

    print("meta:", sample.meta)


if __name__ == "__main__":
    main()