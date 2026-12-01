"""Build a small, artificial DREAMER-shaped MAT file for an offline walkthrough."""

from pathlib import Path

import numpy as np
from scipy.io import savemat


def _ecg(fs: int, seconds: int, bpm: float, rng: np.random.Generator) -> np.ndarray:
    time = np.arange(seconds * fs) / fs
    phase = (time + 0.2) % (60 / bpm)
    beats = np.zeros_like(time)
    for center, width, height in ((0.12, 0.025, 0.12), (0.25, 0.009, -0.16),
                                  (0.27, 0.012, 1.0), (0.30, 0.013, -0.24), (0.50, 0.05, 0.26)):
        beats += height * np.exp(-0.5 * np.square((phase - center) / width))
    drift = 0.045 * np.sin(2 * np.pi * 0.22 * time)
    return np.column_stack((beats + drift + rng.normal(0, 0.014, time.size),
                            -0.72 * beats + drift + rng.normal(0, 0.020, time.size)))


def write_demo_mat(path: Path) -> None:
    """Create two subjects and six clips each, including both types of midpoint ties."""
    rng = np.random.default_rng(42)
    fs = 256
    subjects = np.empty((1, 2), dtype=object)
    arousal = np.array([5, 4, 2, 1, 3, 4])
    valence = np.array([4, 2, 5, 1, 5, 3])
    for subject_index in range(subjects.size):
        stimuli = np.empty((arousal.size, 1), dtype=object)
        baselines = np.empty_like(stimuli)
        for clip in range(arousal.size):
            resting_bpm = 62 + 6 * subject_index
            baselines[clip, 0] = _ecg(fs, 31, resting_bpm, rng)
            stimuli[clip, 0] = _ecg(fs, 34 + clip, resting_bpm + 2 + 3 * arousal[clip], rng)
        subjects[0, subject_index] = {
            "ECG": {"stimuli": stimuli, "baseline": baselines},
            "ScoreArousal": arousal.reshape(-1, 1), "ScoreValence": valence.reshape(-1, 1),
        }
    savemat(path, {"DREAMER": {"ECG_SamplingRate": fs, "Data": subjects}}, do_compression=True)
