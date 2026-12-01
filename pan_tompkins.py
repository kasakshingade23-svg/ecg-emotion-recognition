"""Offline, rate-aware Pan–Tompkins QRS detector implemented without a detector library.

The processing and decision stages follow Pan and Tompkins (1985). A zero-phase
Butterworth section replaces the original 200 Hz causal integer-filter pair, and
a centered integrator and local alignment preserve the source sample indices.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage, signal


@dataclass(frozen=True)
class PanStages:
    bandpass: np.ndarray
    derivative: np.ndarray
    squared: np.ndarray
    integrated: np.ndarray
    candidates: np.ndarray
    threshold: np.ndarray
    peaks: np.ndarray


def _signal(ecg, fs: float) -> np.ndarray:
    values = np.asarray(ecg)
    if values.ndim != 1 or np.iscomplexobj(values) or not np.issubdtype(values.dtype, np.number):
        raise ValueError("ECG must be a real one-dimensional numeric trace.")
    if not np.isfinite(fs) or fs < 40:
        raise ValueError("QRS detection requires a sampling rate of at least 40 Hz.")
    values = values.astype(float, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("ECG contains nonfinite samples. Resolve acquisition gaps before QRS detection.")
    return values


def _local_index(values: np.ndarray, center: int, radius: int, polarity: float = 0.0) -> int:
    start = max(0, center - radius)
    end = min(values.size, center + radius + 1)
    local = values[start:end]
    score = polarity * local if polarity else np.abs(local)
    return start + int(np.argmax(score))


def pan_tompkins(ecg, fs: float) -> PanStages:
    """Expose all processing stages and accepted peak locations in source samples."""
    values = _signal(ecg, fs)
    empty = np.empty(0, dtype=np.int64)
    if values.size < max(10, round(0.40 * fs)) or np.ptp(values) <= np.finfo(float).eps:
        blank = np.zeros_like(values)
        return PanStages(blank, blank, blank, blank, empty, blank, empty)

    sos = signal.butter(3, (5.0, 15.0), btype="bandpass", fs=fs, output="sos")
    bandpass = signal.sosfiltfilt(sos, values, padlen=min(values.size - 1, 3 * (2 * len(sos) + 1)))
    # The original five-point derivative spans four 200 Hz intervals. The stride
    # keeps roughly the same physical support when operating at another rate.
    stride = max(1, round(fs / 200))
    kernel = np.zeros(4 * stride + 1)
    kernel[::stride] = np.array([-1, -2, 0, 2, 1]) * fs / (8 * stride)
    derivative = ndimage.correlate1d(bandpass, kernel, mode="nearest")
    squared = derivative ** 2
    integrated = ndimage.uniform_filter1d(squared, max(1, round(0.150 * fs)), mode="nearest")
    candidates, _ = signal.find_peaks(integrated, distance=max(1, round(0.145 * fs)))
    if not candidates.size:
        return PanStages(bandpass, derivative, squared, integrated, candidates, np.zeros_like(values), empty)

    def samples(seconds: float) -> int:
        return max(1, round(seconds * fs))

    qrs_indices = np.array([_local_index(bandpass, int(index), samples(0.100)) for index in candidates])
    integrated_amplitude = integrated[candidates]
    filtered_amplitude = np.abs(bandpass[qrs_indices])
    slopes = np.array([np.max(np.abs(derivative[max(0, index - samples(0.055)):
                                                    min(values.size, index + samples(0.055) + 1)]))
                       for index in qrs_indices])
    training_count = max(1, int(np.searchsorted(candidates, candidates[0] + samples(7))))
    signal_i = float(np.percentile(integrated_amplitude[:training_count], 90))
    noise_i = float(np.percentile(integrated_amplitude[:training_count], 25))
    signal_f = float(np.percentile(filtered_amplitude[:training_count], 90))
    noise_f = float(np.percentile(filtered_amplitude[:training_count], 25))

    picked: list[int] = []
    skipped: list[int] = []
    thresholds = np.empty(candidates.size)
    refractory = samples(0.20)
    t_wave_limit = samples(0.36)

    def resembles_t_wave(candidate: int, previous: int) -> bool:
        gap = int(qrs_indices[candidate] - qrs_indices[previous])
        return gap < t_wave_limit and slopes[candidate] < 0.5 * slopes[previous]

    def search_back(next_sample: int, threshold_i: float, threshold_f: float) -> list[int]:
        recent = np.diff(qrs_indices[picked[-9:]])
        if not recent.size:
            return []
        expected = float(np.median(recent))
        recovered = []
        previous = picked[-1]
        while next_sample - qrs_indices[previous] > 1.66 * expected:
            # Limit the search to the first plausible missed beat, then repeat
            # for a second missed beat instead of skipping straight to it.
            options = [candidate for candidate in skipped
                       if refractory <= qrs_indices[candidate] - qrs_indices[previous] <= 1.66 * expected
                       and qrs_indices[candidate] <= next_sample - refractory
                       and integrated_amplitude[candidate] >= 0.5 * threshold_i
                       and filtered_amplitude[candidate] >= 0.5 * threshold_f
                       and not resembles_t_wave(candidate, previous)]
            if not options:
                break
            previous = max(options, key=integrated_amplitude.__getitem__)
            recovered.append(previous)
        return recovered

    for index, sample in enumerate(qrs_indices):
        threshold_i = noise_i + 0.25 * max(signal_i - noise_i, 0.0)
        threshold_f = noise_f + 0.25 * max(signal_f - noise_f, 0.0)
        thresholds[index] = threshold_i
        if len(picked) >= 2:
            recovered = search_back(int(sample), threshold_i, threshold_f)
            for candidate in recovered:
                signal_i = 0.25 * integrated_amplitude[candidate] + 0.75 * signal_i
                signal_f = 0.25 * filtered_amplitude[candidate] + 0.75 * signal_f
            picked.extend(recovered)
        separated = not picked or sample - qrs_indices[picked[-1]] >= refractory
        wave_like = bool(picked and resembles_t_wave(index, picked[-1]))
        if separated and not wave_like and integrated_amplitude[index] >= threshold_i and filtered_amplitude[index] >= threshold_f:
            picked.append(index)
            signal_i = 0.125 * integrated_amplitude[index] + 0.875 * signal_i
            signal_f = 0.125 * filtered_amplitude[index] + 0.875 * signal_f
        else:
            if separated:
                skipped.append(index)
            noise_i = 0.125 * integrated_amplitude[index] + 0.875 * noise_i
            noise_f = 0.125 * filtered_amplitude[index] + 0.875 * noise_f
        if picked:
            # Older rejected candidates cannot be recovered and need not be kept.
            skipped = [candidate for candidate in skipped if qrs_indices[candidate] > qrs_indices[picked[-1]]]

    if len(picked) >= 2:
        picked.extend(search_back(values.size - 1, float(thresholds[-1]), noise_f + 0.25 * max(signal_f - noise_f, 0.0)))
    aligned: list[int] = []
    for center in qrs_indices[picked]:
        polarity = float(np.sign(bandpass[center]))
        peak = _local_index(values, int(center), samples(0.048), polarity)
        if not aligned or peak - aligned[-1] >= refractory:
            aligned.append(peak)
    display_threshold = np.interp(np.arange(values.size), candidates, thresholds)
    return PanStages(bandpass, derivative, squared, integrated, candidates, display_threshold,
                     np.asarray(aligned, dtype=np.int64))


def detect_r_peaks(ecg, fs: float) -> np.ndarray:
    """Return sorted source-sample indices of accepted dominant QRS deflections."""
    return pan_tompkins(ecg, fs).peaks


def plot_pan_stages(ecg, fs: float, result: PanStages, output: str | Path,
                    start_seconds: float = 0, seconds: float = 8) -> None:
    """Save all detection stages plus a distinct accepted-peak pulse display."""
    import matplotlib.pyplot as plt

    values = _signal(ecg, fs)
    start = max(0, int(round(start_seconds * fs)))
    stop = min(values.size, start + int(round(seconds * fs)))
    if stop <= start:
        raise ValueError("Plot interval does not overlap the ECG.")
    time = np.arange(start, stop) / fs
    view = slice(start, stop)
    beats = result.peaks[(result.peaks >= start) & (result.peaks < stop)]
    candidates = result.candidates[(result.candidates >= start) & (result.candidates < stop)]
    figure, axes = plt.subplots(6, 1, figsize=(11, 8.2), sharex=True, layout="constrained")
    traces = (values, result.bandpass, result.derivative, result.squared, result.integrated)
    labels = ("Input ECG", "Band-pass", "Derivative", "Squared", "150 ms integral")
    for axis, trace, label in zip(axes, traces, labels):
        axis.plot(time, trace[view], color="#087f8c", linewidth=1.15)
        axis.set_ylabel(label, fontsize=9)
    axes[0].scatter(beats / fs, values[beats], color="#bf3655", s=20, zorder=3, label="Accepted peaks")
    axes[0].legend(loc="upper right", frameon=False)
    axes[4].plot(time, result.threshold[view], color="#bf3655", linewidth=0.9, label="Adaptive threshold")
    axes[4].scatter(candidates / fs, result.integrated[candidates], color="#3b5165", marker=".", s=13)
    axes[4].legend(loc="upper right", frameon=False)
    axes[5].vlines(beats / fs, 0, 1, color="#bf3655", linewidth=1.5)
    axes[5].set(ylim=(0, 1.15), yticks=[0, 1], ylabel="QRS pulses", xlabel="Time (s)")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.margins(x=0)
    figure.suptitle("Pan–Tompkins QRS detection stages", fontsize=16, fontweight="bold")
    figure.savefig(output, dpi=150)
    plt.close(figure)
