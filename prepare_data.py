"""Prepare Phase 2 ECG from released files or official PeakAffectDS ZIPs."""

import argparse
from collections.abc import Iterator
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import re
import shutil
import tempfile
from zipfile import ZipFile

import numpy as np
from scipy.signal import resample_poly

from data_loader import iter_trials, write_trial_dataset
from trial import Trial


RATING_NAME = re.compile(r"(\d{2})\.csv", re.IGNORECASE)
VOLTAGE_NAME = re.compile(r"(\d{2})-\d{2}-\d{2}\.csv", re.IGNORECASE)


def _members(archive: ZipFile, pattern: re.Pattern) -> dict[str, list]:
    subjects = {}
    for entry in archive.infolist():
        match = pattern.fullmatch(Path(entry.filename).name)
        if match and not entry.is_dir():
            subjects.setdefault(match.group(1), []).append(entry)
    return subjects


def _copy_csv(archive: ZipFile, member, destination: Path) -> None:
    # The output uses the validated basename only, never the archive's directory path.
    with archive.open(member) as source, (destination / Path(member.filename).name).open("xb") as target:
        shutil.copyfileobj(source, target)


def iter_peak_zip(rating_file: Path, recordings: list[Path], subject_ids: set[str] | None = None) -> Iterator[Trial]:
    """Stage one participant at a time and reuse the verified PeakAffect CSV adapter."""
    visited = set()
    with ZipFile(rating_file) as ratings:
        ratings_by_subject = _members(ratings, RATING_NAME)
        for path in recordings:
            with ZipFile(path) as traces:
                traces_by_subject = _members(traces, VOLTAGE_NAME)
                for subject, entries in sorted(traces_by_subject.items()):
                    if subject_ids is not None and subject not in subject_ids:
                        continue
                    if subject in visited:
                        raise ValueError(f"Duplicate physiology archives for participant {subject}.")
                    proposals = ratings_by_subject.get(subject, ())
                    if len(proposals) != 1:
                        raise ValueError(f"Expected one ratings file for participant {subject}.")
                    visited.add(subject)
                    print(f"Loading PeakAffectDS participant {subject}", flush=True)
                    with tempfile.TemporaryDirectory(prefix="peak-subject-") as directory:
                        temporary = Path(directory)
                        _copy_csv(ratings, proposals[0], temporary)
                        for entry in entries:
                            _copy_csv(traces, entry, temporary)
                        yield from iter_trials("peakaffect", temporary)
    if subject_ids is not None and not subject_ids <= visited:
        raise ValueError(f"Physiology files missing for participants {', '.join(sorted(subject_ids - visited))}.")


def _resample(trace: np.ndarray | None, source_hz: float, target_hz: float) -> np.ndarray | None:
    if trace is None or source_hz == target_hz:
        return trace
    ratio = Fraction(target_hz / source_hz).limit_denominator(10_000)
    if not np.isfinite(trace).all():
        raise ValueError("Resampling requires finite ECG. Use --target-hz 0 to keep acquisition gaps at their native rate.")
    return resample_poly(trace, ratio.numerator, ratio.denominator, padtype="line")


def resample_trial(trial: Trial, target_hz: float) -> Trial:
    """Use the same anti-aliasing resampler on stimulus and neutral arrays."""
    if target_hz == 0 or trial.fs == target_hz:
        return trial
    return replace(trial, fs=target_hz, ecg=_resample(trial.ecg, trial.fs, target_hz),
                   baseline_ecg=_resample(trial.baseline_ecg, trial.fs, target_hz))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Extracted release folder or MATLAB file")
    source.add_argument("--ratings-zip", type=Path, help="Official PeakAffectDS ratings ZIP")
    parser.add_argument("--recordings-zip", type=Path, nargs="+", help="Official PeakAffectDS physiology archives")
    parser.add_argument("--subjects", nargs="+", help="Optional two-digit PeakAffectDS participant IDs for ZIP input")
    parser.add_argument("--dataset", choices=("peakaffect", "dreamer", "amigos"), default="peakaffect")
    parser.add_argument("--lead", help="One lead from the dataset release")
    parser.add_argument("--target-hz", type=float, default=256, help="Anti-alias resampling target; 0 keeps the native rate")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.target_hz) or (args.target_hz != 0 and args.target_hz <= 100):
        parser.error("--target-hz must exceed 100 Hz or be zero.")
    if args.ratings_zip:
        if args.dataset != "peakaffect" or not args.recordings_zip or args.lead is not None:
            parser.error("--ratings-zip requires PeakAffectDS --recordings-zip files, using the released Lead II.")
        subjects = {str(value).zfill(2) for value in args.subjects} if args.subjects else None
        trials = iter_peak_zip(args.ratings_zip, args.recordings_zip, subjects)
    else:
        if args.recordings_zip or args.subjects:
            parser.error("--recordings-zip and --subjects require --ratings-zip.")
        trials = iter_trials(args.dataset, args.input, args.lead)
    try:
        audit = write_trial_dataset((resample_trial(trial, args.target_hz) for trial in trials), args.output)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Dataset error: {error}\n")
    print(f"Wrote {audit['trials']} trials from {audit['subjects']} participants to {args.output}")


if __name__ == "__main__":
    main()
