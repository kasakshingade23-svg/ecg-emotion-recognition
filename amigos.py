"""Read individual short-video trials from the preprocessed AMIGOS MAT release."""

from collections.abc import Iterator
from pathlib import Path
import re
import warnings

import numpy as np
from scipy.io import loadmat

from trial import Trial


_PARTICIPANT_FILE = re.compile(r"Data_Preprocessed_P(\d+)\.mat", re.IGNORECASE)
_MAT_FIELDS = ("joined_data", "labels_selfassessment")
_PREPROCESSED_RATE = 128.0
_SHORT_TRIAL_SLOTS = 16
_ALL_TRIAL_SLOTS = 20
_BASELINE_SAMPLES = 5 * int(_PREPROCESSED_RATE)
_ECG_COLUMNS = {"ECG1": 14, "ECG2": 15}


def _participant_files(root: Path) -> dict[int, Path]:
    if not root.exists():
        raise FileNotFoundError(f"AMIGOS input does not exist: {root}")

    files = [root] if root.is_file() else root.rglob("*")
    participants: dict[int, Path] = {}
    for path in files:
        match = _PARTICIPANT_FILE.fullmatch(path.name)
        if match is None or not path.is_file():
            continue
        participant = int(match.group(1))
        if participant in participants:
            raise ValueError(
                f"Duplicate AMIGOS participant P{participant:02d}: "
                f"{participants[participant]} and {path}"
            )
        participants[participant] = path

    if not participants:
        raise ValueError(
            f"No Data_Preprocessed_P*.mat files found at {root}. Supply an "
            "extracted preprocessed AMIGOS folder or one participant MAT file."
        )
    return participants


def _trial_cells(path: Path) -> tuple[np.ndarray, np.ndarray]:
    try:
        data = loadmat(path, variable_names=_MAT_FIELDS)
    except (NotImplementedError, ValueError, OSError) as error:
        raise ValueError(
            f"Could not read {path} as a preprocessed, non-HDF5 AMIGOS MAT file: {error}"
        ) from error

    cells = []
    for field in _MAT_FIELDS:
        value = data.get(field)
        if value is None or value.dtype.kind != "O" or value.ndim != 2 or 1 not in value.shape:
            raise ValueError(f"{path}: expected the MATLAB cell vector {field!r}.")
        cells.append(value.ravel())

    signals, ratings = cells
    if len(signals) != len(ratings) or not 1 <= len(signals) <= _ALL_TRIAL_SLOTS:
        raise ValueError(f"{path}: inconsistent AMIGOS signal and rating slot counts.")
    return signals, ratings


def _select_ecg(matrix: np.ndarray, column: int, context: str) -> np.ndarray:
    if matrix.ndim != 2 or matrix.dtype.kind not in "fiu":
        raise ValueError(f"{context}: expected a real two-dimensional signal matrix.")

    # The joined grid contains 14 EEG columns, two ECG columns, and possibly GSR.
    rows_are_channels = matrix.shape[0] in (16, 17)
    columns_are_channels = matrix.shape[1] in (16, 17)
    if rows_are_channels == columns_are_channels:
        raise ValueError(f"{context}: expected an unambiguous 16- or 17-channel matrix.")
    if rows_are_channels:
        matrix = matrix.T
    if matrix.shape[0] <= _BASELINE_SAMPLES:
        raise ValueError(f"{context}: ECG has no samples after the 5-second baseline.")

    # Copy the selected lead so retaining a trial cannot retain the full joined matrix.
    return np.array(matrix[:, column], dtype=float, copy=True)


def iter_amigos(
    root: Path,
    lead: str | None = None,
    sampling_rate: float | None = None,
) -> Iterator[Trial]:
    """Yield one ECG lead per usable short-video trial in extracted participant files.

    The published preprocessed joined grid is 128 Hz. The first 640 samples of
    a short trial are a fixation recording, kept here for auditing. Five seconds
    does not meet the project's matched-duration 10/30/60-second HRV requirements.
    Trial IDs refer to release slots, while stimulus IDs require a separate mapping.
    """
    selected_lead = "ECG1" if lead is None else lead.strip().upper()
    if selected_lead not in _ECG_COLUMNS:
        raise ValueError(f"Unsupported AMIGOS lead {lead!r}. Choose ECG1 or ECG2.")
    if sampling_rate is not None and sampling_rate != _PREPROCESSED_RATE:
        raise ValueError(
            "The preprocessed AMIGOS joined_data layout uses 128 Hz. "
            "The native acquisition files use a different layout and are unsupported."
        )

    participants = _participant_files(Path(root))
    for participant in sorted(participants):
        path = participants[participant]
        subject_id = f"P{participant:02d}"
        signals, ratings = _trial_cells(path)
        for index in range(min(len(signals), _SHORT_TRIAL_SLOTS)):
            trial_id = f"{index + 1:02d}"
            context = f"{path}, short-video slot {trial_id}"
            matrix = signals[index]
            score = ratings[index]
            if matrix.size == 0 or score.size == 0:
                warnings.warn(f"{context}: skipped empty signal or rating.", stacklevel=2)
                continue
            if score.dtype.kind not in "fiu" or score.size < 2:
                raise ValueError(f"{context}: expected numeric arousal and valence ratings.")
            arousal, valence = map(float, score.ravel()[:2])
            if not all(1 <= rating <= 9 for rating in (arousal, valence)):
                warnings.warn(f"{context}: skipped missing or out-of-range rating.", stacklevel=2)
                continue

            ecg = _select_ecg(matrix, _ECG_COLUMNS[selected_lead], context)
            baseline = ecg[:_BASELINE_SAMPLES]
            stimulus = ecg[_BASELINE_SAMPLES:]
            if not np.isfinite(stimulus).any():
                warnings.warn(f"{context}: skipped ECG with no finite stimulus samples.", stacklevel=2)
                continue
            if not np.isfinite(baseline).any():
                warnings.warn(f"{context}: fixation ECG has no finite samples.", stacklevel=2)
                baseline = None

            yield Trial(
                dataset="amigos",
                subject_id=subject_id,
                trial_id=trial_id,
                ecg=stimulus,
                fs=_PREPROCESSED_RATE,
                arousal=arousal,
                valence=valence,
                lead=selected_lead,
                units="unknown",
                baseline_ecg=baseline,
                baseline_id=f"{subject_id}/{trial_id}/fixation" if baseline is not None else None,
            )
