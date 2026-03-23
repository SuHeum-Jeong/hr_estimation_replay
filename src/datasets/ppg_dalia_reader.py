from __future__ import annotations

from pathlib import Path
import pickle
import numpy as np

from src.datasets.base_reader import BaseReader, SessionData


class PPGDaliaReader(BaseReader):
    def __init__(self, root_dir: str | Path):
        self.root_dir = Path(root_dir)

    def list_sessions(self) -> list[str]:
        sessions = []
        for path in sorted(self.root_dir.iterdir()):
            if path.is_dir() and path.name.startswith("S"):
                sessions.append(path.name)
        return sessions

    def load_session(self, session_id: str) -> SessionData:
        session_dir = self.root_dir / session_id
        pkl_path = session_dir / f"{session_id}.pkl"

        if not pkl_path.exists():
            raise FileNotFoundError(f"PPG-DaLiA pickle file not found: {pkl_path}")

        with open(pkl_path, "rb") as f:
            data = pickle.load(f, encoding="latin1")

        signal = data.get("signal", {})
        label = data.get("label", None)

        # PPG-DaLiA의 일반적인 Empatica E4/BioHarness 구조를 가정
        wrist = signal.get("wrist", {})
        chest = signal.get("chest", {})

        bvp = wrist.get("BVP", None)
        acc = wrist.get("ACC", None)
        ecg = chest.get("ECG", None)

        if bvp is None:
            raise ValueError(f"BVP signal not found in {pkl_path}")

        ppg = np.asarray(bvp, dtype=np.float32)
        if ppg.ndim == 1:
            ppg = ppg[:, None]

        if acc is not None:
            acc = np.asarray(acc, dtype=np.float32)

        if ecg is not None:
            ecg = np.asarray(ecg, dtype=np.float32)
            if ecg.ndim == 1:
                ecg = ecg[:, None]

        hr = None
        if label is not None:
            hr = np.asarray(label, dtype=np.float32)

        return SessionData(
            dataset_name="PPG-DaLiA",
            subject_id=session_id,
            session_id=session_id,
            ppg=ppg,
            fs_ppg=64.0,   # PPG-DaLiA wrist BVP 일반 설정
            acc=acc,
            fs_acc=32.0 if acc is not None else None,
            ecg=ecg,
            fs_ecg=700.0 if ecg is not None else None,
            hr=hr,
            fs_hr=2.0 if hr is not None else None,
            meta={
                "source_file": str(pkl_path),
            },
        )