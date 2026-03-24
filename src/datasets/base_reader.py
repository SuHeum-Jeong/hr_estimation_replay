from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import numpy as np

# 공통 반환 형식
@dataclass
class SessionData:
    dataset_name: str
    subject_id: str
    session_id: str

    ppg: np.ndarray
    fs_ppg: float

    acc: Optional[np.ndarray] = None
    fs_acc: Optional[float] = None

    ecg: Optional[np.ndarray] = None
    fs_ecg: Optional[float] = None

    hr: Optional[np.ndarray] = None
    fs_hr: Optional[float] = None

    timestamps: Optional[np.ndarray] = None
    labels: Optional[np.ndarray] = None
    meta: Optional[dict] = None

# 모든 reader가 따라야 하는 최소 인터페이스
class BaseReader(ABC):
    @abstractmethod
    def list_sessions(self) -> list[str]:
        """읽을 수 있는 session id 목록 반환"""
        raise NotImplementedError

    @abstractmethod
    def load_session(self, session_id: str) -> SessionData:
        """특정 session 하나를 공통 포맷(SessionData)으로 읽기"""
        raise NotImplementedError

    def load_all_sessions(self) -> list[SessionData]:
        sessions = []
        for session_id in self.list_sessions():
            sessions.append(self.load_session(session_id))
        return sessions