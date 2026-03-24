# src/datasets/kid_ppg_preprocessed_reader.py
from dataclasses import dataclass
import pickle
import numpy as np


@dataclass
class KidPPGPreprocessedData:
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    act: np.ndarray
    source_file: str


class KidPPGPreprocessedReader:
    def __init__(self, path: str):
        self.path = path

    def load(self) -> KidPPGPreprocessedData:
        with open(self.path, "rb") as f:
            data = pickle.load(f, encoding="latin1")

        return KidPPGPreprocessedData(
            X=data["X"],
            y=data["y"],
            groups=data["groups"],
            act=data["act"],
            source_file=self.path,
        )