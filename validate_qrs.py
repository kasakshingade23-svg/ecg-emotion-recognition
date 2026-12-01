"""Validate R-peak detection on annotated ECG and compare with NeuroKit2."""

import argparse
import csv
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from pan_tompkins import detect_r_peaks, pan_tompkins, plot_pan_stages


# WFDB beat annotation symbols. Rhythm changes, waveform markers and quality
# annotations are excluded from the reference beat counts.
WFDB_BEAT_SYMBOLS = frozenset("NLRBAaJSVrFejnE/fQ")


def match_peaks(reference, predicted, fs: float, tolerance_ms: float = 100) -> dict:
    """Match ascending event sequences one-to-one within the stated tolerance."""
    reference = np.sort(np.unique(np.asarray(reference, dtype=np.int64)))
    predicted = np.sort(np.unique(np.asarray(predicted, dtype=np.int64)))
    if not np.isfinite(fs) or fs <= 0 or not np.isfinite(tolerance_ms) or tolerance_ms <= 0:
        raise ValueError("Sampling rate and matching tolerance must be positive and finite.")
    tolerance = fs * tolerance_ms / 1000
    ref_index, pred_index = 0, 0
    absolute_errors = []
    while ref_index < reference.size and pred_index < predicted.size:
        difference = int(predicted[pred_index] - reference[ref_index])
        if difference < -tolerance:
            pred_index += 1
        elif difference > tolerance:
            ref_index += 1
        else:
            absolute_errors.append(abs(difference) * 1000 / fs)
            ref_index += 1
            pred_index += 1
    tp = len(absolute_errors)
    return _metrics(tp, int(predicted.size) - tp, int(reference.size) - tp, float(sum(absolute_errors)))


def _metrics(tp: int, fp: int, fn: int, timing_error_sum: float) -> dict:
    return {
        "reference_beats": tp + fn, "detected_beats": tp + fp, "tp": tp, "fp": fp, "fn": fn,
        "sensitivity": tp / (tp + fn) if tp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "mean_absolute_timing_ms": timing_error_sum / tp if tp else None,
        "matched_absolute_timing_sum_ms": timing_error_sum,
    }


def _neurokit_peaks(ecg: np.ndarray, fs: float) -> np.ndarray:
    import neurokit2 as nk

    sampling_rate = round(fs)
    clean = nk.ecg_clean(ecg, sampling_rate=sampling_rate, method="neurokit")
    _, info = nk.ecg_peaks(clean, sampling_rate=sampling_rate, method="neurokit", correct_artifacts=False)
    return np.asarray(info["ECG_R_Peaks"], dtype=np.int64)


def _score(dataset: str, tracing: str, reference_name: str, reference: np.ndarray,
           ecg: np.ndarray, fs: float, tolerance_ms: float, seconds_excluded: float,
           compare: bool) -> list[dict]:
    pan = detect_r_peaks(ecg, fs)
    detectors = {"Pan–Tompkins": pan}
    if compare:
        detectors["NeuroKit2"] = _neurokit_peaks(ecg, fs)
    guard = round(fs * seconds_excluded)
    stop = ecg.size - guard

    def inside(peaks: np.ndarray) -> np.ndarray:
        return peaks[(peaks >= guard) & (peaks < stop)]

    common = {"dataset": dataset, "record_or_case": tracing, "sampling_rate_hz": fs,
              "scored_seconds": (stop - guard) / fs, "matching_tolerance_ms": tolerance_ms,
              "boundary_excluded_each_end_seconds": seconds_excluded}
    if reference_name == "NeuroKit2 agreement comparator":
        return [{**common, "detector": "Pan–Tompkins", "reference": reference_name,
                 **match_peaks(inside(detectors["NeuroKit2"]), inside(pan), fs, tolerance_ms)}]
    rows = [{**common, "detector": detector, "reference": reference_name,
             **match_peaks(inside(reference), inside(peaks), fs, tolerance_ms)}
            for detector, peaks in detectors.items()]
    return rows


def _mitdb_cases(folder: Path, records: list[str] | None):
    import wfdb

    records = records or sorted(header.stem for header in folder.glob("*.hea"))
    if not records:
        raise FileNotFoundError(f"No WFDB recordings found in {folder}.")
    for name in records:
        if not name.isdecimal():
            raise ValueError(f"Expected a numeric MIT-BIH record name, got {name!r}.")
        prefix = str(folder / name)
        record = wfdb.rdrecord(prefix, channels=[0], physical=True)
        annotations = wfdb.rdann(prefix, "atr")
        use = np.array([symbol in WFDB_BEAT_SYMBOLS for symbol in annotations.symbol])
        yield name, record.p_signal[:, 0], float(record.fs), annotations.sample[use]


def validate(output: str | Path, synthetic: str | Path | None = None,
             mit_dir: str | Path | None = None, records: list[str] | None = None,
             peakaffect: str | Path | None = None, tolerance_ms: float = 100,
             compare: bool = True) -> dict:
    """Write annotated-reference and optional library agreement results and a stage plot."""
    if synthetic is None and mit_dir is None and peakaffect is None:
        raise ValueError("Supply at least one --synthetic, --mit-dir or --peakaffect input.")
    if not np.isfinite(tolerance_ms) or tolerance_ms <= 0:
        raise ValueError("Tolerance must be positive and finite.")
    if peakaffect is not None and not compare:
        raise ValueError("The unannotated PeakAffectDS comparison requires NeuroKit2.")
    if compare:
        try:
            import neurokit2  # noqa: F401
        except ImportError as error:
            raise ValueError("Install NeuroKit2 for comparison, or use --pan-only on annotated input.") from error
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Validation output exists: {output}.")

    rows = []
    plot_case = None
    if synthetic is not None:
        with np.load(synthetic, allow_pickle=False) as source:
            fs = float(source["fs"].item())
            reference = source["r_peak_samples"]
            for name in ("clean_ecg", *(key for key in source.files if key.startswith("noisy_"))):
                ecg = source[name]
                rows.extend(_score("synthetic", name, "simulator R peaks", reference, ecg, fs,
                                   tolerance_ms, 1.0, compare))
            plot_case = source["noisy_combined"] if "noisy_combined" in source else source["clean_ecg"], fs
    if mit_dir is not None:
        for name, ecg, fs, reference in _mitdb_cases(Path(mit_dir), records):
            rows.extend(_score("MIT-BIH", name, "WFDB beat annotations", reference, ecg, fs,
                               tolerance_ms, 1.0, compare))
            if plot_case is None:
                plot_case = ecg, fs
    if peakaffect is not None:
        with np.load(peakaffect, allow_pickle=False) as source:
            ecg, fs = source["ecg"], float(source["fs"].item())
        rows.extend(_score("PeakAffectDS", Path(peakaffect).stem, "NeuroKit2 agreement comparator",
                           np.empty(0), ecg, fs, tolerance_ms, 1.0, True))
        if plot_case is None:
            plot_case = ecg, fs

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["detector"], row["reference"])].append(row)
    summary = []
    for (dataset, detector, reference), group in grouped.items():
        totals = {key: sum(row[key] for row in group) for key in ("tp", "fp", "fn")}
        timing_error_sum = sum(row["matched_absolute_timing_sum_ms"] for row in group)
        summary.append({"dataset": dataset, "detector": detector, "reference": reference,
                        "records_or_cases": len(group), **_metrics(**totals, timing_error_sum=timing_error_sum)})
    result = {"matching_tolerance_ms": tolerance_ms, "excluded_each_end_seconds": 1.0,
              "agreement_note": "For PeakAffectDS, NeuroKit2 is a comparator without human annotations.",
              "timing_note": "MIT-BIH annotation locations represent beat fiducials. Timing error can reflect the selected lead.",
              "pooled": summary}

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".qrs-", dir=output.parent) as directory:
        stage = Path(directory) / "results"
        stage.mkdir()
        with (stage / "qrs_validation.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (stage / "qrs_validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        import matplotlib

        matplotlib.use("Agg")
        plot_ecg, plot_fs = plot_case
        plot_pan_stages(plot_ecg, plot_fs, pan_tompkins(plot_ecg, plot_fs),
                        stage / "pan_tompkins_stages.png", start_seconds=1.0)
        stage.rename(output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New QRS validation results folder")
    parser.add_argument("--synthetic", type=Path, help="Phase 3 benchmark_signals.npz")
    parser.add_argument("--mit-dir", type=Path, help="Directory with PhysioNet MIT-BIH .hea/.dat/.atr files")
    parser.add_argument("--records", nargs="+", help="MIT-BIH record numbers, e.g. 100 103 119 200 202")
    parser.add_argument("--peakaffect", type=Path, help="Optional Phase 3 one-trial NPZ for detector agreement")
    parser.add_argument("--tolerance-ms", type=float, default=100)
    parser.add_argument("--pan-only", action="store_true", help="Skip NeuroKit2 on annotated cases")
    args = parser.parse_args()
    try:
        print(json.dumps(validate(args.output, args.synthetic, args.mit_dir, args.records, args.peakaffect,
                                  args.tolerance_ms, compare=not args.pan_only), indent=2))
    except (ImportError, OSError, ValueError, KeyError) as error:
        parser.exit(2, f"QRS validation error: {error}\n")


if __name__ == "__main__":
    main()
