"""Read extracted PeakAffectDS CSVs using the official archive layout."""

from __future__ import annotations

import csv
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from trial import Trial


_RATINGS_NAME = re.compile(r"\d{2}")
_RECORDING_NAME = re.compile(r"(\d{2})-(0[1-7]-0[1-6])")
_STIMULUS_NAME = re.compile(r"0[1-7]-0[1-6]")
_FS = 2000.0


def _is_neutral(stimulus_id: str) -> bool:
    return stimulus_id.startswith("01-")


def _read_ratings(path: Path) -> Iterator[tuple[str, float, float, str | None]]:
    previous = None
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if [field.strip().casefold() for field in header] != [
            "filename", "emotion", "valence", "arousal"
        ]:
            raise ValueError(f"{path}: expected filename, emotion, valence, arousal columns")
        for row in reader:
            if not row:
                continue
            location = f"{path}:{reader.line_num}"
            if len(row) != 4:
                raise ValueError(f"{location}: expected four rating fields")
            stimulus_id = Path(row[0].strip()).stem
            if not _STIMULUS_NAME.fullmatch(stimulus_id):
                raise ValueError(f"{location}: unrecognized stimulus ID {stimulus_id!r}")
            if stimulus_id in seen:
                raise ValueError(f"{location}: duplicate stimulus ID {stimulus_id}")
            seen.add(stimulus_id)
            if not _is_neutral(stimulus_id):
                try:
                    valence = float(row[2])
                    arousal = float(row[3])
                except ValueError as error:
                    raise ValueError(f"{location}: expected numeric valence and arousal") from error
                if not (1 <= valence <= 7 and 1 <= arousal <= 7):
                    raise ValueError(f"{location}: valence and arousal must be on the 1–7 scale")
                # Rating rows reflect presentation order. The neutral clip immediately
                # before an emotional clip is its baseline, regardless of the file IDs.
                baseline_id = previous if previous is not None and _is_neutral(previous) else None
                yield stimulus_id, arousal, valence, baseline_id
            previous = stimulus_id


def _read_ecg(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        first_row = next(csv.reader(stream), [])
        if len(first_row) < 4:
            raise ValueError(f"{path}: expected at least four physiology columns")
        if first_row[3].strip().casefold() != "ecg":
            stream.seek(0)
        try:
            # Column four is the Lead II ECG in mV in the original archive.
            signal = np.loadtxt(stream, delimiter=",", usecols=3, ndmin=1)
        except ValueError as error:
            raise ValueError(f"{path}: invalid ECG column ({error})") from error
    if signal.size == 0:
        raise ValueError(f"{path}: ECG column is empty")
    return signal


def iter_peakaffect(root: Path) -> Iterator[Trial]:
    """Yield rated emotional trials from extracted physiology and rating archives."""
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"{root}: expected a folder with extracted PeakAffectDS CSV files")

    recordings: dict[str, dict[str, Path]] = {}
    ratings: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.casefold() != ".csv" or not path.is_file():
            continue
        recording_name = _RECORDING_NAME.fullmatch(path.stem)
        if recording_name:
            subject_id, stimulus_id = recording_name.groups()
            subject_files = recordings.setdefault(subject_id, {})
            if stimulus_id in subject_files:
                raise ValueError(f"{path}: duplicate physiology file for {subject_id}/{stimulus_id}")
            subject_files[stimulus_id] = path
        elif _RATINGS_NAME.fullmatch(path.stem):
            if path.stem in ratings:
                raise ValueError(f"{path}: duplicate ratings file for participant {path.stem}")
            ratings[path.stem] = path

    if not recordings or not ratings:
        raise ValueError(f"{root}: extract both the physiology and ratings ZIP archives here")

    yielded = False
    for subject_id, subject_files in recordings.items():
        rating_path = ratings.get(subject_id)
        if rating_path is None:
            raise ValueError(f"{root}: missing ratings CSV for participant {subject_id}")
        subject_ratings = list(_read_ratings(rating_path))
        rated_ids = {stimulus_id for stimulus_id, *_ in subject_ratings}
        unrated = [key for key in subject_files if not _is_neutral(key) and key not in rated_ids]
        if unrated:
            raise ValueError(f"{rating_path}: missing ratings for stimuli {', '.join(unrated)}")

        for stimulus_id, arousal, valence, baseline_id in subject_ratings:
            stimulus_path = subject_files.get(stimulus_id)
            if stimulus_path is None:
                continue
            baseline_path = subject_files.get(baseline_id) if baseline_id is not None else None
            yielded = True
            yield Trial(
                dataset="peakaffect",
                subject_id=subject_id,
                trial_id=stimulus_id,
                stimulus_id=stimulus_id,
                ecg=_read_ecg(stimulus_path),
                fs=_FS,
                arousal=arousal,
                valence=valence,
                lead="Lead II",
                units="mV",
                baseline_ecg=_read_ecg(baseline_path) if baseline_path is not None else None,
                baseline_id=baseline_id if baseline_path is not None else None,
            )

    if not yielded:
        raise ValueError(f"{root}: no emotional ECG files matched their participant ratings")
