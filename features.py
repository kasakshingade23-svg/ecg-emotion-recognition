"""Extract aligned HRV, ECG morphology, statistics, and DWT features."""

import argparse
import csv
import json
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import pywt
from scipy import ndimage, signal, stats
from scipy.spatial import cKDTree

from pan_tompkins import detect_r_peaks


FEATURE_NAMES = (
    "mean_rr_ms", "sdnn_ms", "rmssd_ms", "pnn50", "mean_hr_bpm", "std_hr_bpm",
    "vlf_ms2", "lf_ms2", "hf_ms2", "lf_hf_ratio",
    "sd1_ms", "sd2_ms", "sd1_sd2_ratio", "sample_entropy", "approx_entropy", "dfa_alpha1",
    "qrs_width_proxy_ms", "r_amplitude", "qt_proxy_ms", "qtc_bazett_proxy_ms", "qt_rr_ratio",
    "signal_mean", "signal_variance", "signal_skewness", "signal_excess_kurtosis",
    "dwt_d1_energy_frac", "dwt_d2_energy_frac", "dwt_d3_energy_frac", "dwt_d4_energy_frac",
    "dwt_d5_energy_frac", "dwt_a5_energy_frac",
)


def nn_intervals(peaks, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Return RR end times and quality-screened intervals in ms, preserving gaps.

    The local rule rejects implausible and abrupt intervals for this research
    task. It is a quality screen, with no rhythm diagnosis or ectopy labelling.
    """
    points = np.asarray(peaks)
    if points.ndim != 1 or np.iscomplexobj(points) or not np.issubdtype(points.dtype, np.number):
        raise ValueError("Peaks must be a one-dimensional numeric sample-index array.")
    if not np.isfinite(fs) or fs <= 0 or not np.isfinite(points).all() or np.any(points < 0):
        raise ValueError("Peak indices and a positive sampling rate must be finite.")
    rr = np.diff(points.astype(float)) * 1000 / fs
    if np.any(rr <= 0):
        raise ValueError("Peak indices must be strictly increasing.")
    times = points[1:] / fs
    plausible = (rr >= 300) & (rr <= 2000)
    if np.count_nonzero(plausible) >= 5:
        replacement = float(np.median(rr[plausible]))
        median = ndimage.median_filter(np.where(plausible, rr, replacement), size=5, mode="nearest")
        plausible &= np.abs(rr - median) <= 0.25 * median
    return times, np.where(plausible, rr, np.nan)


def _hrv_time(rr: np.ndarray) -> dict[str, float]:
    valid = rr[np.isfinite(rr)]
    if not valid.size:
        return {}
    changes = np.diff(rr)
    changes = changes[np.isfinite(changes)]
    hr = 60000.0 / valid
    values = {"mean_rr_ms": np.mean(valid), "mean_hr_bpm": np.mean(hr)}
    if valid.size >= 2:
        values.update(sdnn_ms=np.std(valid, ddof=1), std_hr_bpm=np.std(hr, ddof=1))
    if changes.size:
        values.update(rmssd_ms=np.sqrt(np.mean(changes ** 2)), pnn50=100 * np.mean(np.abs(changes) > 50))
    good_pairs = np.isfinite(rr[:-1]) & np.isfinite(rr[1:])
    if np.count_nonzero(good_pairs) >= 2:
        first, second = rr[:-1][good_pairs], rr[1:][good_pairs]
        sd1 = np.std((second - first) / np.sqrt(2), ddof=1)
        sd2 = np.std((second + first) / np.sqrt(2), ddof=1)
        values.update(sd1_ms=sd1, sd2_ms=sd2, sd1_sd2_ratio=sd1 / sd2 if sd2 > 0 else np.nan)
    return values


def _band_power(frequencies: np.ndarray, density: np.ndarray, low: float, high: float) -> float:
    inside = (frequencies > low) & (frequencies < high)
    points = np.r_[low, frequencies[inside], high]
    powers = np.interp(points, frequencies, density)
    return float(np.trapezoid(powers, points))


def _hrv_frequency(times: np.ndarray, rr: np.ndarray) -> dict[str, float]:
    if rr.size < 40 or np.count_nonzero(np.isfinite(rr)) / rr.size < 0.90:
        return {}
    valid = np.isfinite(rr)
    times, rr = times[valid], rr[valid]
    duration = times[-1] - times[0]
    if duration < 67 or np.max(np.diff(times)) > 5:
        return {}
    interpolated_times = np.arange(times[0], times[-1], 0.25)
    interpolated_rr = np.interp(interpolated_times, times, rr)
    welch_limit = 16384 if duration >= 3031 else 4096
    frequencies, density = signal.welch(interpolated_rr, fs=4, window="hann",
                                        nperseg=min(interpolated_rr.size, welch_limit), detrend="linear")
    # Require ~10 cycles of the lower edge for a band before reporting it.
    # VLF additionally requires frequency resolution that covers its lowest bins.
    values = {"hf_ms2": _band_power(frequencies, density, 0.15, 0.40)}
    if duration >= 250:
        values["lf_ms2"] = _band_power(frequencies, density, 0.04, 0.15)
        values["lf_hf_ratio"] = values["lf_ms2"] / values["hf_ms2"] if values["hf_ms2"] > 1e-12 else np.nan
    if duration >= 3031:
        values["vlf_ms2"] = _band_power(frequencies, density, 0.0033, 0.04)
    return values


def _longest_run(values: np.ndarray) -> np.ndarray:
    edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(values), False]))
    if not edges.size:
        return np.empty(0)
    starts, ends = edges[::2], edges[1::2]
    best = int(np.argmax(ends - starts))
    return values[starts[best]:ends[best]]


def _hrv_nonlinear(rr: np.ndarray) -> dict[str, float]:
    nn = _longest_run(rr)
    values = {}
    scale = np.std(nn, ddof=1) if nn.size >= 2 else 0.0
    if nn.size >= 20 and scale > 1e-9:
        tolerance = 0.2 * scale
        windows_2 = np.lib.stride_tricks.sliding_window_view(nn, 2)
        windows_3 = np.lib.stride_tricks.sliding_window_view(nn, 3)

        def counts(windows: np.ndarray) -> np.ndarray:
            tree = cKDTree(windows)
            return tree.query_ball_point(windows, tolerance, p=np.inf, return_length=True)

        likelihood_2 = np.log(counts(windows_2) / len(windows_2)).mean()
        likelihood_3 = np.log(counts(windows_3) / len(windows_3)).mean()
        values["approx_entropy"] = likelihood_2 - likelihood_3
        matching_2 = np.sum(counts(windows_2[:-1]) - 1)
        matching_3 = np.sum(counts(windows_3) - 1)
        if matching_2 > 0 and matching_3 > 0:
            values["sample_entropy"] = -np.log(matching_3 / matching_2)

    if nn.size >= 32 and scale > 1e-9:
        integrated = np.cumsum(nn - np.mean(nn))
        sizes = []
        fluctuations = []
        for size in range(4, 17):
            count = nn.size // size
            if count < 2:
                break
            forward = integrated[:count * size].reshape(count, size)
            backward = integrated[-count * size:].reshape(count, size)
            detrended = signal.detrend(np.vstack((forward, backward)), axis=1, type="linear")
            rms = np.sqrt(np.mean(detrended ** 2))
            if rms > 1e-9:
                sizes.append(size)
                fluctuations.append(rms)
        if len(sizes) >= 4:
            values["dfa_alpha1"] = np.polyfit(np.log(sizes), np.log(fluctuations), deg=1)[0]
    return values


def _morphology(ecg: np.ndarray, fs: float, peaks: np.ndarray) -> dict[str, float]:
    if not len(peaks) or ecg.size < 3:
        return {}
    # Width uses local QRS slopes, and QT uses a T-wave tail tangent. Both
    # are waveform proxies suitable for a classifier, with no clinical use.
    def samples(seconds: float) -> int:
        return max(1, round(fs * seconds))

    amplitude, widths, qt, qtc, qt_rr = [], [], [], [], []
    slope = np.gradient(ecg)
    for i, r in enumerate(peaks):
        left, right = int(r) - samples(0.095), int(r) + samples(0.095)
        if left < samples(0.065) or right >= ecg.size:
            continue
        baseline = float(np.median(ecg[left - samples(0.065):left]))
        height = abs(ecg[r] - baseline)
        amplitude.append(height)
        around = np.abs(slope[left:right + 1])
        event = np.flatnonzero(around >= 0.16 * np.max(around))
        if not event.size or np.max(around) <= 1e-12:
            continue
        onset, offset = (left + event[0], left + event[-1])
        width = (offset - onset) / fs
        if 0.025 <= width <= 0.19:
            widths.append(width * 1000)
        if i == len(peaks) - 1 or height <= 1e-12:
            continue
        following = int(peaks[i + 1])
        rr = (following - r) / fs
        first_t = max(offset + samples(0.035), int(r) + samples(0.10))
        end_t = min(following - samples(0.105), int(r) + samples(0.52), ecg.size)
        if end_t - first_t < samples(0.11) or not 0.30 <= rr <= 2:
            continue
        t_values = ecg[first_t:end_t] - baseline
        t_peak = first_t + int(np.argmax(np.abs(t_values)))
        t_height = ecg[t_peak] - baseline
        if abs(t_height) < 0.065 * height or end_t - t_peak < samples(0.05):
            continue
        polarity = np.sign(t_height)
        tail = slope[t_peak:end_t] * polarity
        steepest = t_peak + int(np.argmin(tail))
        fall = slope[steepest] * polarity
        if fall >= -1e-12:
            continue
        t_end = steepest - (ecg[steepest] - baseline) * polarity / fall
        qt_seconds = (t_end - onset) / fs
        if t_peak + samples(0.02) <= t_end < end_t and 0.16 <= qt_seconds <= 0.60:
            qt.append(1000 * qt_seconds)
            qtc.append(1000 * qt_seconds / np.sqrt(rr))
            qt_rr.append(qt_seconds / rr)

    return {name: float(np.median(measures)) for name, measures in (
        ("qrs_width_proxy_ms", widths), ("r_amplitude", amplitude), ("qt_proxy_ms", qt),
        ("qtc_bazett_proxy_ms", qtc), ("qt_rr_ratio", qt_rr),
    ) if measures}


def _wavelet_energy(ecg: np.ndarray, fs: float) -> dict[str, float]:
    # Normalize the sampling grid so a named detail band has the same nominal
    # frequency range for DREAMER, AMIGOS, and PeakAffectDS.
    if fs != 256:
        ratio = Fraction(256.0 / fs).limit_denominator(1000)
        ecg = signal.resample_poly(ecg, ratio.numerator, ratio.denominator)
    if pywt.dwt_max_level(ecg.size, pywt.Wavelet("sym4").dec_len) < 5:
        return {}
    approximation, *details = pywt.wavedec(ecg, "sym4", level=5, mode="periodization")
    bands = (*reversed(details), approximation)
    energies = np.array([np.sum(band ** 2) for band in bands])
    if energies.sum() <= 0:
        return {}
    return dict(zip(FEATURE_NAMES[-6:], energies / energies.sum(), strict=True))


def extract_features(ecg, fs: float, peaks=None) -> dict[str, float]:
    """Return a stable feature schema with NaN for unavailable measurements."""
    original = np.asarray(ecg)
    if original.ndim != 1 or not original.size or np.iscomplexobj(original):
        raise ValueError("Feature extraction requires a finite real one-dimensional ECG window.")
    ecg = original.astype(float, copy=False)
    if not np.isfinite(ecg).all() or not np.isfinite(fs) or fs < 40:
        raise ValueError("Feature extraction requires a finite ECG and at least 40 Hz sampling.")
    if peaks is None:
        peaks = detect_r_peaks(ecg, fs)
    peaks = np.asarray(peaks)
    if peaks.size and (not np.issubdtype(peaks.dtype, np.integer) or np.any(peaks >= ecg.size)):
        raise ValueError("Provided peaks must be integer sample indices within this ECG window.")
    times, rr = nn_intervals(peaks, fs)
    features = dict.fromkeys(FEATURE_NAMES, np.nan)
    features.update(signal_mean=np.mean(ecg), signal_variance=np.var(ecg))
    if ecg.size >= 4 and np.std(ecg) > 1e-12:
        features.update(signal_skewness=stats.skew(ecg, bias=False),
                        signal_excess_kurtosis=stats.kurtosis(ecg, fisher=True, bias=False))
    features.update(_hrv_time(rr))
    features.update(_hrv_frequency(times, rr))
    features.update(_hrv_nonlinear(rr))
    features.update(_morphology(ecg, fs, peaks))
    features.update(_wavelet_energy(ecg, fs))
    return {name: float(value) if np.isfinite(value) else float("nan") for name, value in features.items()}


def _slice(values: np.ndarray, start: str, stop: str) -> np.ndarray:
    left, right = int(start), int(stop)
    if not 0 <= left < right <= values.size:
        raise ValueError(f"Window {left}:{right} is outside a {values.size}-sample trace.")
    return values[left:right]


def export_features(source: str | Path, output: str | Path, seconds: float | None = None) -> dict:
    """Compute input and matched neutral features per Phase 3 window, preserving labels."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Feature CSV already exists: {output}.")
    if seconds is not None and (not np.isfinite(seconds) or seconds <= 0):
        raise ValueError("Window seconds must be positive and finite.")
    output.parent.mkdir(parents=True, exist_ok=True)
    count, with_baseline, empty_hrv = 0, 0, 0
    cache_key = None
    baseline_cache = {}
    with tempfile.TemporaryDirectory(prefix=".features-", dir=output.parent) as directory:
        stage = Path(directory) / "features.csv"
        with (source / "windows.csv").open(newline="", encoding="utf-8-sig") as inputs, \
                stage.open("w", newline="", encoding="utf-8") as destination:
            reader = csv.DictReader(inputs)
            appended = FEATURE_NAMES + tuple(f"delta_{name}" for name in FEATURE_NAMES)
            writer = csv.DictWriter(destination, fieldnames=tuple(reader.fieldnames or ()) + appended)
            writer.writeheader()
            for row in reader:
                if seconds is not None and not np.isclose(float(row["requested_seconds"]), seconds):
                    continue
                if row["trace_path"] != cache_key:
                    trace = (source / row["trace_path"]).resolve()
                    if not trace.is_relative_to(source):
                        raise ValueError("Phase 3 trace path leaves the input folder.")
                    with np.load(trace, allow_pickle=False) as data:
                        ecg, baseline, fs = data["ecg"], data["baseline_ecg"], float(data["fs"].item())
                    cache_key = row["trace_path"]
                    baseline_cache.clear()
                window = _slice(ecg, row["stimulus_start_sample"], row["stimulus_stop_sample"])
                features = extract_features(window, fs)
                empty_hrv += int(not np.isfinite(features["mean_rr_ms"]))
                bounds = (row["baseline_start_sample"], row["baseline_stop_sample"])
                neutral = {}
                if all(bounds):
                    if bounds not in baseline_cache:
                        matched = _slice(baseline, *bounds)
                        if matched.size != window.size:
                            raise ValueError("Stimulus and matched baseline windows have different lengths.")
                        baseline_cache[bounds] = extract_features(matched, fs)
                    neutral = baseline_cache[bounds]
                    with_baseline += 1
                values = {name: value if np.isfinite(value) else "" for name, value in features.items()}
                for name, value in features.items():
                    reference = neutral.get(name, np.nan)
                    values[f"delta_{name}"] = value - reference if np.isfinite(value) and np.isfinite(reference) else ""
                writer.writerow({**row, **values})
                count += 1
        if not count:
            raise ValueError("No windows match the requested length. Check Phase 3 audit.json.")
        stage.rename(output)
    return {"windows": count, "with_matched_baseline": with_baseline, "windows_without_valid_rr": empty_hrv,
            "feature_columns": len(FEATURE_NAMES)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Phase 3 output containing windows.csv")
    parser.add_argument("--output", type=Path, required=True, help="New feature CSV path")
    parser.add_argument("--seconds", type=float, help="Export just one window duration")
    args = parser.parse_args()
    try:
        print(json.dumps(export_features(args.input, args.output, args.seconds), indent=2))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(2, f"Feature extraction error: {error}\n")


if __name__ == "__main__":
    main()
