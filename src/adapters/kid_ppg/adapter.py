from __future__ import annotations

import numpy as np


def convert_to_kid_ppg_format(ds: dict) -> dict:
    """
    ds: concat_sample_sets output

    return: dict 형태 (KID-PPG 스타일)
    """

    ppg = ds["ppg"]      # [N, 512, 1]
    acc = ds["acc"]      # [N, 512, 3]
    hr = ds["hr"]        # [N]

    # squeeze PPG channel
    ppg = ppg.squeeze(-1)   # [N, 512]

    return {
        "ppg": ppg,
        "acc": acc,
        "hr": hr,
    }