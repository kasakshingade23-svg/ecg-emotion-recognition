"""Filter Phase 2 ECG traces and index duration-matched windows for later phases."""

import argparse
import csv
import json
import math
import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from denoising import filter_ecg


DEFAULT_DURATIONS = (10.0, 30.0, 60.0)
IDENTITY_FIELDS = ("dataset", "subject_id", "trial_id", "stimulus_id", "baseline_id", "lead", "units")
LABEL_FIELDS = ("arousal_rating", "valence_rating", "arousal_label", "valence_label", "quadrant_label")
METADATA_FIELDS = IDENTITY_FIELDS + LABEL_FIELDS
TRIAL_FIELDS = METADATA_FIELDS + (
    "sampling_rate_hz", "stimulus_samples", "baseline_samples", "invalid_stimulus_samples",
    "invalid_baseline_samples", "notch_hz", "trace_path",
)
WINDOW_FIELDS = METADATA_FIELDS + (
    "trace_path", "sampling_rate_hz", "requested_seconds", "window_samples", "hop_samples",
    "stimulus_start_sample", "stimulus_stop_sample", "stimulus_start_seconds", "stimulus_stop_seconds",
    "baseline_start_sample", "baseline_stop_sample",
)


def _window_geometry(fs: float, seconds: float, overlap: float) -> tuple[int, int]:
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling rate must be positive and finite.")
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Window duration must be positive and finite.")
    if not math.isfinite(overlap) or not 0 <= overlap < 1:
        raise ValueError("Overlap must be a fraction in [0, 1).")
    length = round(fs * seconds)
    hop = round(length * (1 - overlap))
    if length < 1 or hop < 1:
        raise ValueError("Duration or overlap is too small for a whole-sample window and hop.")
    return length, hop


def window_bounds(sample_count: int, fs: float, seconds: float,
                  overlap: float = 0.5) -> Iterator[tuple[int, int]]:
    """Yield zero-based [start, stop) pairs for complete, unpadded windows."""
    if sample_count < 0:
        raise ValueError("Sample count cannot be negative.")
    length, hop = _window_geometry(fs, seconds, overlap)
    for start in range(0, sample_count - length + 1, hop):
        yield start, start + length


def preprocess_trace(ecg: np.ndarray, fs: float, notch_hz: float | None = 50.0) -> np.ndarray:
    """Filter each contiguous finite run and retain missing sections as NaN."""
    raw = np.asarray(ecg)
    if raw.ndim != 1 or np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise ValueError("ECG must be a one-dimensional real numeric array.")
    if not math.isfinite(fs) or fs <= 80:
        raise ValueError("The 40 Hz upper cutoff requires a finite sampling rate above 80 Hz.")
    if notch_hz is not None and (not math.isfinite(notch_hz) or not 0 < notch_hz < fs / 2):
        raise ValueError("Notch frequency must be below Nyquist. Use --notch off if needed.")
    clean = np.full(raw.size, np.nan, dtype=float)
    finite = np.isfinite(raw)
    edges = np.flatnonzero(np.diff(np.r_[False, finite, False]))
    # Runs shorter than one second are too short to use for this offline pipeline.
    minimum = max(32, math.ceil(fs))
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        if stop - start >= minimum:
            clean[start:stop] = filter_ecg(raw[start:stop], fs, notch_hz=notch_hz)
    return clean


def _inputs(source: Path) -> Iterator[tuple[dict, Path]]:
    if source.is_dir():
        source = source / "manifest.csv"
    if source.suffix.lower() == ".npz":
        yield {"dataset": "single", "subject_id": "unknown", "trial_id": source.stem}, source
        return
    if source.suffix.lower() != ".csv" or not source.is_file():
        raise ValueError(f"Expected a Phase 2 folder, manifest CSV, or NPZ file at {source}.")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = {"dataset", "subject_id", "trial_id", "trace_path"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{source}: manifest is missing {', '.join(sorted(missing))}.")
        parent = source.parent.resolve()
        for row in reader:
            required = ("dataset", "subject_id", "trial_id", "trace_path")
            if any(not row[key] for key in required):
                raise ValueError(f"{source}:{reader.line_num}: empty trial identity or trace path.")
            path = (parent / row["trace_path"]).resolve()
            if not path.is_relative_to(parent):
                raise ValueError(f"{source}: trace_path escapes the export folder.")
            yield row, path


def _load_trace(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    try:
        with np.load(path, allow_pickle=False) as arrays:
            ecg = arrays["ecg"]
            baseline = arrays["baseline_ecg"] if "baseline_ecg" in arrays else np.empty(0)
            fs = float(arrays["fs"].item())
    except (OSError, KeyError, AttributeError, ValueError) as error:
        raise ValueError(f"{path}: expected phase 2 NPZ keys ecg and fs, with optional baseline_ecg.") from error
    if ecg.size == 0:
        raise ValueError(f"{path}: stimulus ECG is empty.")
    return ecg, baseline, fs


def _select_notch(dataset: str, setting: str) -> float | None:
    if setting == "off" or (setting == "auto" and dataset == "peakaffect"):
        return None
    return 50.0 if setting == "auto" else float(setting)


def _export_trial(row: dict, source: Path, stage: Path, number: int, durations: tuple[float, ...],
                  overlap: float, notch: str, trial_writer: csv.DictWriter, window_writer: csv.DictWriter,
                  totals: dict[float, Counter]) -> None:
    ecg, baseline, fs = _load_trace(source)
    if row.get("sampling_rate_hz") and float(row["sampling_rate_hz"]) != fs:
        raise ValueError(f"{source}: NPZ sampling rate disagrees with the Phase 2 manifest.")
    metadata = {field: row.get(field, "") for field in METADATA_FIELDS}
    notch_hz = _select_notch(metadata["dataset"], notch)
    stimulus = preprocess_trace(ecg, fs, notch_hz)
    neutral = preprocess_trace(baseline, fs, notch_hz)
    trace_path = f"traces/{number:06d}.npz"
    np.savez_compressed(stage / trace_path, ecg=stimulus, baseline_ecg=neutral, fs=fs)
    shared = {**metadata, "sampling_rate_hz": fs, "trace_path": trace_path}
    stimulus_valid = np.isfinite(stimulus)
    baseline_valid = np.isfinite(neutral)
    trial_writer.writerow({
        **shared, "stimulus_samples": stimulus.size, "baseline_samples": neutral.size,
        "invalid_stimulus_samples": np.count_nonzero(~stimulus_valid),
        "invalid_baseline_samples": np.count_nonzero(~baseline_valid), "notch_hz": notch_hz,
    })

    for seconds in durations:
        length, hop = _window_geometry(fs, seconds, overlap)
        counts = totals[seconds]
        if stimulus.size < length:
            counts["trials_too_short"] += 1
        baseline_start = neutral.size - length
        has_baseline = baseline_start >= 0 and baseline_valid[baseline_start:].all()
        for start, stop in window_bounds(stimulus.size, fs, seconds, overlap):
            if not stimulus_valid[start:stop].all():
                counts["rejected_invalid"] += 1
                continue
            counts["accepted"] += 1
            counts["with_matched_baseline"] += int(has_baseline)
            window_writer.writerow({
                **shared, "requested_seconds": seconds, "window_samples": length, "hop_samples": hop,
                "stimulus_start_sample": start, "stimulus_stop_sample": stop,
                "stimulus_start_seconds": start / fs, "stimulus_stop_seconds": stop / fs,
                "baseline_start_sample": baseline_start if has_baseline else None,
                "baseline_stop_sample": neutral.size if has_baseline else None,
            })


def export_preprocessed(source: str | Path, output: str | Path,
                        durations: Iterable[float] = DEFAULT_DURATIONS, overlap: float = 0.5,
                        notch: str = "auto") -> dict:
    """Write filtered trials and window indices without duplicating waveform arrays."""
    source, output = Path(source), Path(output)
    durations = tuple(float(seconds) for seconds in durations)
    if not durations or len(durations) != len(set(durations)):
        raise ValueError("Provide one or more distinct window durations.")
    for seconds in durations:
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Window durations must be positive and finite.")
    if not math.isfinite(overlap) or not 0 <= overlap < 1:
        raise ValueError("Overlap must be a fraction in [0, 1).")
    if notch not in {"auto", "off", "50", "60"}:
        raise ValueError("Notch must be auto, off, 50, or 60.")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new output folder.")
    output.parent.mkdir(parents=True, exist_ok=True)
    totals = {seconds: Counter(accepted=0, rejected_invalid=0, with_matched_baseline=0, trials_too_short=0)
              for seconds in durations}
    trial_keys = set()

    with tempfile.TemporaryDirectory(prefix=".phase3-", dir=output.parent) as directory:
        stage = Path(directory) / "dataset"
        (stage / "traces").mkdir(parents=True)
        with (stage / "trials.csv").open("w", newline="", encoding="utf-8") as trial_file, \
             (stage / "windows.csv").open("w", newline="", encoding="utf-8") as window_file:
            trial_writer = csv.DictWriter(trial_file, fieldnames=TRIAL_FIELDS)
            window_writer = csv.DictWriter(window_file, fieldnames=WINDOW_FIELDS)
            trial_writer.writeheader()
            window_writer.writeheader()
            for number, (row, path) in enumerate(_inputs(source), start=1):
                key = tuple(row[field] for field in ("dataset", "subject_id", "trial_id"))
                if key in trial_keys:
                    raise ValueError(f"Duplicate dataset/subject/trial key {key}.")
                trial_keys.add(key)
                _export_trial(row, path, stage, number, durations, overlap, notch, trial_writer, window_writer, totals)
        if not trial_keys:
            raise ValueError("No input trials found.")

        audit = {"trials": len(trial_keys), "overlap_fraction": overlap, "notch_setting": notch,
                 "bandpass_hz": [0.5, 40.0], "durations_seconds": {f"{key:g}": value for key, value in totals.items()}}
        (stage / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Phase 2 folder, manifest CSV, or one NPZ trace")
    parser.add_argument("--output", type=Path, required=True, help="New directory for preprocessed output")
    parser.add_argument("--seconds", type=float, nargs="+", default=DEFAULT_DURATIONS, help="Window durations in seconds")
    parser.add_argument("--overlap", type=float, default=0.5, help="Shared fraction between adjacent windows")
    parser.add_argument("--notch", choices=("auto", "off", "50", "60"), default="auto")
    args = parser.parse_args()
    try:
        audit = export_preprocessed(args.input, args.output, args.seconds, args.overlap, args.notch)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Preprocessing error: {error}\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
