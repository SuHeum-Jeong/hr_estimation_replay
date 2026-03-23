from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from src.canonical.io import load_windowed_samples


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


class PPGWindowDataset(Dataset):
    def __init__(
        self,
        data_dict: dict,
        use_acc: bool = True,
        ppg_channel_first: bool = False,
        acc_channel_first: bool = False,
    ):
        self.ppg = data_dict["ppg"].astype(np.float32)   # [N, L, C]
        self.acc = data_dict["acc"].astype(np.float32)   # [N, L, C]
        self.hr = data_dict["hr"].astype(np.float32)     # [N]
        self.subject_id = data_dict["subject_id"]

        self.use_acc = use_acc
        self.ppg_channel_first = ppg_channel_first
        self.acc_channel_first = acc_channel_first

        if len(self.ppg) != len(self.hr):
            raise RuntimeError("PPG and HR length mismatch.")
        if self.use_acc and len(self.acc) != len(self.hr):
            raise RuntimeError("ACC and HR length mismatch.")

    def __len__(self) -> int:
        return len(self.hr)

    def __getitem__(self, idx: int) -> dict:
        ppg = self.ppg[idx]   # [L, C]
        acc = self.acc[idx]   # [L, C]
        hr = self.hr[idx]     # scalar

        if self.ppg_channel_first:
            ppg = np.transpose(ppg, (1, 0))  # [C, L]

        if self.acc_channel_first:
            acc = np.transpose(acc, (1, 0))  # [C, L]

        sample = {
            "ppg": torch.tensor(ppg, dtype=torch.float32),
            "hr": torch.tensor(hr, dtype=torch.float32),
            "subject_id": self.subject_id[idx],
        }

        if self.use_acc:
            sample["acc"] = torch.tensor(acc, dtype=torch.float32)

        return sample