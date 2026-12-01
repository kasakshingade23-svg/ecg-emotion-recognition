"""Common representation of one rated video trial and its neutral ECG."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Trial:
    dataset: str
    subject_id: str
    trial_id: str
    ecg: np.ndarray
    fs: float
    arousal: float
    valence: float
    lead: str
    units: str
    baseline_ecg: np.ndarray | None = None
    stimulus_id: str | None = None
    baseline_id: str | None = None
