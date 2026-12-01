"""Load single-lead ECG trials and export an audited dataset for later phases."""

import argparse
import csv
import json
import math
import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from trial import Trial


MIDPOINTS = {"dreamer": 3, "amigos": 5, "peakaffect": 4}
QUADRANTS = ("HAHV", "HALV", "LAHV", "LALV")


@dataclass(frozen=True)
class Labels:
    arousal: str | None
    valence: str | None
    quadrant: str | None


def label_ratings(arousal: float, valence: float, midpoint: float) -> Labels:
    """Binarize each rating around the scale midpoint, preserving midpoint ties."""
    ratings = (float(arousal), float(valence))
    maximum = 2 * midpoint - 1
    if not (math.isfinite(midpoint) and midpoint > 1):
        raise ValueError("Rating midpoint must be finite and above 1.")
    if not all(math.isfinite(value) and 1 <= value <= maximum for value in ratings):
        raise ValueError(f"Expected arousal and valence in [1, {maximum:g}], got {ratings}.")

    def side(value: float) -> str | None:
        if value == midpoint:
            return None
        return "High" if value > midpoint else "Low"

    arousal_label, valence_label = map(side, ratings)
    quadrant = None
    if arousal_label and valence_label:
        quadrant = f"{arousal_label[0]}A{valence_label[0]}V"
    return Labels(arousal_label, valence_label, quadrant)


def labels_for_trial(trial: Trial) -> Labels:
    return label_ratings(trial.arousal, trial.valence, MIDPOINTS[trial.dataset])


def _dreamer_file(root: Path) -> Path:
    if root.is_file():
        return root
    if not root.is_dir():
        raise FileNotFoundError(f"DREAMER input does not exist: {root}")
    candidates = sorted(path for path in root.rglob("*") if path.is_file() and path.name.lower() == "dreamer.mat")
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one DREAMER.mat under {root}, found {len(candidates)}.")
    return candidates[0]


def _mat_entries(value: object) -> list:
    """Read a MATLAB cell/struct collection without flattening its ECG matrices."""
    if isinstance(value, np.ndarray) and value.dtype == object:
        return list(value.ravel(order="F"))
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _select_dreamer_lead(matrix: object, column: int, context: str) -> np.ndarray:
    values = np.asarray(matrix)
    if values.ndim != 2 or values.shape[1] != 2 or np.iscomplexobj(values):
        raise ValueError(f"{context}: expected samples × 2 real ECG channels, found {values.shape}.")
    if not np.issubdtype(values.dtype, np.number) or not values.shape[0]:
        raise ValueError(f"{context}: expected nonempty numeric ECG.")
    return np.ascontiguousarray(values[:, column], dtype=float)


def iter_dreamer(root: Path, lead: str | None = None, sampling_rate: float | None = None) -> Iterator[Trial]:
    """Read the DREAMER release, using either ECG column 1 or column 2."""
    lead = "1" if lead is None else str(lead)
    if lead not in {"1", "2"}:
        raise ValueError("DREAMER --lead must be 1 or 2 (MATLAB column number).")
    column = int(lead) - 1
    path = _dreamer_file(root)
    try:
        data = loadmat(path, simplify_cells=True, variable_names=["DREAMER"])["DREAMER"]
        fs = float(data["ECG_SamplingRate"])
        subjects = _mat_entries(data["Data"])
    except (KeyError, TypeError, ValueError, NotImplementedError) as error:
        raise ValueError(f"{path}: expected a SciPy-readable DREAMER.mat with DREAMER.Data and ECG_SamplingRate.") from error
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError(f"{path}: invalid ECG_SamplingRate {fs!r}.")
    if sampling_rate is not None and sampling_rate != fs:
        raise ValueError(f"{path}: --sampling-rate {sampling_rate:g} disagrees with ECG_SamplingRate {fs:g}.")
    if not subjects:
        raise ValueError(f"{path}: DREAMER.Data contains no participants.")

    for index, subject in enumerate(subjects, start=1):
        subject_id = f"{index:02d}"
        try:
            ecg = subject["ECG"]
            stimuli = _mat_entries(ecg["stimuli"])
            baselines = _mat_entries(ecg["baseline"])
            arousal = np.asarray(subject["ScoreArousal"], dtype=float).ravel(order="F")
            valence = np.asarray(subject["ScoreValence"], dtype=float).ravel(order="F")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: invalid ECG or rating fields for participant {subject_id}.") from error
        if not stimuli or not (len(stimuli) == len(baselines) == arousal.size == valence.size):
            raise ValueError(f"{path}: stimulus, baseline, and rating counts differ for participant {subject_id}.")

        for index, (stimulus, baseline, arousal_score, valence_score) in enumerate(
            zip(stimuli, baselines, arousal, valence, strict=True), start=1
        ):
            trial_id = f"{index:02d}"
            context = f"{path} participant {subject_id} trial {trial_id}"
            waveform = _select_dreamer_lead(stimulus, column, f"{context} stimulus")
            neutral = None
            if np.asarray(baseline).size:
                neutral = _select_dreamer_lead(baseline, column, f"{context} baseline")
            yield Trial(
                dataset="dreamer", subject_id=subject_id, trial_id=trial_id, ecg=waveform,
                fs=fs, arousal=float(arousal_score), valence=float(valence_score),
                lead=lead, units="unknown", baseline_ecg=neutral, stimulus_id=trial_id,
                baseline_id=trial_id if neutral is not None else None,
            )


def iter_trials(dataset: str, root: str | Path, lead: str | None = None,
                sampling_rate: float | None = None) -> Iterator[Trial]:
    """Dispatch to the requested release adapter and validate the rating scale."""
    root = Path(root)
    if dataset == "dreamer":
        trials = iter_dreamer(root, lead, sampling_rate)
    elif dataset == "amigos":
        from amigos import iter_amigos

        trials = iter_amigos(root, lead, sampling_rate)
    elif dataset == "peakaffect":
        from peakaffect import iter_peakaffect

        if lead is not None and str(lead).lower() not in {"ii", "1"}:
            raise ValueError("PeakAffectDS has a single recorded ECG lead, Lead II.")
        if sampling_rate is not None and sampling_rate != 2000:
            raise ValueError("PeakAffectDS released ECG is sampled at 2000 Hz.")
        trials = iter_peakaffect(root)
    else:
        raise ValueError(f"Unknown dataset {dataset!r}. Choose one of {', '.join(MIDPOINTS)}.")

    for trial in trials:
        try:
            labels_for_trial(trial)
        except ValueError as error:
            raise ValueError(f"{dataset} participant {trial.subject_id}, trial {trial.trial_id}: {error}") from error
        yield trial


def baseline_feature_deltas(stimulus: Mapping[str, float | None],
                            neutral: Mapping[str, float | None]) -> dict[str, float | None]:
    """Subtract matched pre-clip features, keeping unavailable measurements missing."""
    deltas = {}
    for name, value in stimulus.items():
        reference = neutral.get(name)
        deltas[name] = (
            float(value - reference)
            if value is not None and reference is not None and math.isfinite(value) and math.isfinite(reference)
            else None
        )
    return deltas


def _window_samples(fs: float, window_seconds: float) -> int:
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling rate must be positive and finite.")
    if not math.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("Feature window duration must be positive and finite.")
    return max(1, round(fs * window_seconds))


def _finite_tail(trace: np.ndarray | None, samples: int) -> np.ndarray | None:
    if trace is None or len(trace) < samples:
        return None
    window = trace[-samples:]
    return window if np.isfinite(window).all() else None


def _waveform_features(window: np.ndarray | None) -> dict[str, float | None]:
    if window is None:
        return dict.fromkeys(("mean", "std", "rms"))
    return {"mean": float(np.mean(window)), "std": float(np.std(window)),
            "rms": float(np.sqrt(np.mean(np.square(window))))}


def summarize_trial(trial: Trial, window_seconds: float = 30.0) -> dict:
    """Record labels, coverage, and a matched-duration waveform baseline example."""
    if trial.ecg.ndim != 1 or not trial.ecg.size:
        raise ValueError(f"{trial.subject_id}/{trial.trial_id}: stimulus ECG must be a nonempty 1-D array.")
    if trial.baseline_ecg is not None and trial.baseline_ecg.ndim != 1:
        raise ValueError(f"{trial.subject_id}/{trial.trial_id}: baseline ECG must be a 1-D array.")
    samples = _window_samples(trial.fs, window_seconds)
    labels = labels_for_trial(trial)
    stimulus = _finite_tail(trial.ecg, samples)
    neutral = _finite_tail(trial.baseline_ecg, samples)
    stimulus_features = _waveform_features(stimulus)
    neutral_features = _waveform_features(neutral)
    delta_features = baseline_feature_deltas(stimulus_features, neutral_features)
    neutral_count = 0 if trial.baseline_ecg is None else len(trial.baseline_ecg)
    row = {
        "dataset": trial.dataset, "subject_id": trial.subject_id, "trial_id": trial.trial_id,
        "stimulus_id": trial.stimulus_id, "baseline_id": trial.baseline_id,
        "lead": trial.lead, "units": trial.units, "sampling_rate_hz": trial.fs,
        "stimulus_samples": len(trial.ecg), "baseline_samples": neutral_count,
        "stimulus_seconds": len(trial.ecg) / trial.fs, "baseline_seconds": neutral_count / trial.fs,
        "arousal_rating": trial.arousal, "valence_rating": trial.valence,
        "arousal_label": labels.arousal, "valence_label": labels.valence, "quadrant_label": labels.quadrant,
        "feature_window_seconds": samples / trial.fs,
        "baseline_eligible": stimulus is not None and neutral is not None,
    }
    for prefix, features in (("stimulus", stimulus_features), ("baseline", neutral_features), ("delta", delta_features)):
        row.update({f"{prefix}_{name}": value for name, value in features.items()})
    return row


def write_trial_dataset(trials: Iterable[Trial], output: str | Path,
                        window_seconds: float = 30.0) -> dict:
    """Export the manifest and raw arrays as a group, leaving any existing output intact."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new output directory.")
    output.parent.mkdir(parents=True, exist_ok=True)

    subjects = set()
    trial_keys = set()
    counts = {"arousal": Counter({"High": 0, "Low": 0, "midpoint": 0}),
              "valence": Counter({"High": 0, "Low": 0, "midpoint": 0}),
              "quadrant": Counter({label: 0 for label in (*QUADRANTS, "midpoint")})}
    baseline_present = baseline_eligible = 0
    with tempfile.TemporaryDirectory(prefix=".phase2-", dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        (stage / "traces").mkdir(parents=True)
        with (stage / "manifest.csv").open("w", encoding="utf-8", newline="") as manifest:
            writer = None
            for number, trial in enumerate(trials, start=1):
                key = (trial.dataset, trial.subject_id, trial.trial_id)
                if key in trial_keys:
                    raise ValueError(f"Duplicate dataset/subject/trial key {key}.")
                trial_keys.add(key)
                subjects.add(key[:2])
                row = summarize_trial(trial, window_seconds)
                row["trace_path"] = f"traces/{number:06d}.npz"
                np.savez_compressed(
                    stage / row["trace_path"], ecg=trial.ecg, fs=trial.fs,
                    baseline_ecg=np.empty(0) if trial.baseline_ecg is None else trial.baseline_ecg,
                )
                if writer is None:
                    writer = csv.DictWriter(manifest, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                for task in counts:
                    counts[task][row[f"{task}_label"] or "midpoint"] += 1
                baseline_present += int(row["baseline_samples"] > 0)
                baseline_eligible += int(row["baseline_eligible"])

        if not trial_keys:
            raise ValueError("No usable trials were found. Check the selected dataset and input layout.")
        audit = {
            "datasets": sorted({dataset for dataset, _ in subjects}),
            "subjects": len(subjects), "trials": len(trial_keys), "class_counts": counts,
            "baseline_present": baseline_present, "baseline_eligible": baseline_eligible,
            "requested_window_seconds": window_seconds,
        }
        (stage / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Released MAT file or extracted dataset directory")
    source.add_argument("--demo", action="store_true", help="Run an artificial DREAMER-shaped dataset")
    parser.add_argument("--dataset", choices=MIDPOINTS, default="dreamer")
    parser.add_argument("--output", type=Path, required=True, help="New directory for manifest, audit, and traces")
    parser.add_argument("--lead", help="DREAMER 1/2, AMIGOS ECG1/ECG2, or PeakAffectDS II")
    parser.add_argument("--sampling-rate", type=float, help="Optional check against the release sampling rate")
    parser.add_argument("--window-seconds", type=float, default=30.0, help="Matched baseline feature window")
    args = parser.parse_args()

    try:
        if args.demo:
            if args.dataset != "dreamer":
                parser.error("--demo uses the DREAMER adapter.")
            from make_demo import write_demo_mat

            with tempfile.TemporaryDirectory(prefix="ecg-demo-") as temp:
                source_path = Path(temp) / "DREAMER.mat"
                write_demo_mat(source_path)
                audit = write_trial_dataset(
                    iter_trials("dreamer", source_path, args.lead, args.sampling_rate), args.output, args.window_seconds
                )
        else:
            audit = write_trial_dataset(
                iter_trials(args.dataset, args.input, args.lead, args.sampling_rate), args.output, args.window_seconds
            )
    except (OSError, ValueError) as error:
        parser.exit(2, f"Dataset error: {error}\n")
    print(f"Wrote {audit['trials']} trials from {audit['subjects']} subjects to {args.output}")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
