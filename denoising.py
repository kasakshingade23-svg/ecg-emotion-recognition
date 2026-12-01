"""Length-preserving denoising methods for one ECG lead.

Fixed filters in this module are forward-backward filters for offline analysis.
The adaptive filter requires a separate, sample-aligned interference reference.
"""

import math

import numpy as np
from scipy import ndimage, signal


def _trace(samples, name: str = "ECG") -> np.ndarray:
    values = np.asarray(samples)
    if values.ndim != 1 or values.size < 2 or np.iscomplexobj(values):
        raise ValueError(f"{name} must be a one-dimensional real trace with at least two samples.")
    try:
        values = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain real numeric values.") from error
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite samples. Handle acquisition gaps first.")
    return values


def _sampling_rate(fs: float) -> float:
    fs = float(fs)
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling rate must be positive and finite.")
    return fs


def _zero_phase(sos: np.ndarray, ecg: np.ndarray) -> np.ndarray:
    # This is SciPy's default SOS pad length, made explicit to report short traces.
    zeros = min(np.count_nonzero(sos[:, 2] == 0), np.count_nonzero(sos[:, 5] == 0))
    pad_length = 3 * (2 * len(sos) + 1 - zeros)
    if ecg.size <= pad_length:
        raise ValueError(f"Zero-phase filtering needs more than {pad_length} samples.")
    return signal.sosfiltfilt(sos, ecg, padlen=pad_length)


def bandpass_filter(ecg, fs: float, low_hz: float = 0.5, high_hz: float = 40.0,
                    order: int = 4) -> np.ndarray:
    """Apply a Butterworth band-pass in SOS form, forward and backward."""
    values = _trace(ecg)
    fs = _sampling_rate(fs)
    if not 0 < low_hz < high_hz < fs / 2:
        raise ValueError("Band-pass cutoffs must satisfy 0 < low < high < Nyquist.")
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("Butterworth order must be a positive integer.")
    sos = signal.butter(order, (low_hz, high_hz), btype="bandpass", fs=fs, output="sos")
    return _zero_phase(sos, values)


def notch_filter(ecg, fs: float, frequency: float = 50.0,
                 quality: float = 30.0) -> np.ndarray:
    """Apply a zero-phase narrow rejection filter at the specified mains frequency."""
    values = _trace(ecg)
    fs = _sampling_rate(fs)
    if not 0 < frequency < fs / 2:
        raise ValueError("Notch frequency must be positive and below Nyquist.")
    if not math.isfinite(quality) or quality <= 0:
        raise ValueError("Notch quality factor must be positive and finite.")
    numerator, denominator = signal.iirnotch(frequency, quality, fs=fs)
    return _zero_phase(signal.tf2sos(numerator, denominator), values)


def remove_baseline_wander(ecg, fs: float, short_seconds: float = 0.20,
                           long_seconds: float = 0.60) -> np.ndarray:
    """Estimate the drifting baseline with two median smoothers and subtract it."""
    values = _trace(ecg)
    fs = _sampling_rate(fs)
    if not (math.isfinite(long_seconds) and 0 < short_seconds < long_seconds):
        raise ValueError("Median widths must satisfy 0 < short < long, in seconds.")
    first_size = 2 * (round(short_seconds * fs) // 2) + 1
    second_size = 2 * (round(long_seconds * fs) // 2) + 1
    if first_size == second_size or values.size < second_size:
        raise ValueError("Baseline estimation needs distinct median widths and a full long window.")
    baseline = ndimage.median_filter(values, size=first_size, mode="reflect")
    baseline = ndimage.median_filter(baseline, size=second_size, mode="reflect")
    return values - baseline


def mains_reference(length: int, fs: float, frequency: float = 50.0) -> np.ndarray:
    """Build two aligned mains quadratures so the fit can track amplitude and phase."""
    fs = _sampling_rate(fs)
    if isinstance(length, bool) or not isinstance(length, (int, np.integer)) or length < 2:
        raise ValueError("Reference length must be an integer of at least two samples.")
    if not 0 < frequency < fs / 2:
        raise ValueError("Reference mains frequency must be positive and below Nyquist.")
    phase = 2 * np.pi * frequency * np.arange(length, dtype=float) / fs
    return np.column_stack((np.sin(phase), np.cos(phase)))


def lms_filter(ecg, reference, taps: int = 8, step_size: float = 0.05) -> np.ndarray:
    """Return the normalized LMS residual using a separate interference reference.

    The reference is shaped (samples,) or (samples, channels). Each channel has
    `taps` adaptive coefficients. The reference must track interference and have
    little ECG content, or the filter may cancel genuine waveform components.
    """
    values = _trace(ecg)
    ref = np.asarray(reference)
    if ref.ndim == 1:
        ref = ref[:, None]
    if ref.ndim != 2 or ref.shape[0] != values.size or ref.shape[1] < 1 or np.iscomplexobj(ref):
        raise ValueError("LMS reference must be real and sample-aligned, with shape (samples, channels).")
    try:
        ref = np.asarray(ref, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("LMS reference must contain real numeric values.") from error
    if not np.isfinite(ref).all():
        raise ValueError("LMS reference contains non-finite samples.")
    if isinstance(taps, bool) or not isinstance(taps, (int, np.integer)) or not 1 <= taps <= values.size:
        raise ValueError("LMS taps must be an integer between 1 and the trace length.")
    if not 0 < step_size < 2:
        raise ValueError("Normalized LMS step size must be strictly between 0 and 2.")

    padded = np.pad(ref, ((taps - 1, 0), (0, 0)))
    weights = np.zeros((ref.shape[1], taps), dtype=float)
    residual = np.empty_like(values)
    for index, sample in enumerate(values):
        # One row per reference channel. The latest tap is at the end of each row.
        history = padded[index:index + taps].T
        estimate = np.sum(weights * history)
        error = sample - estimate
        residual[index] = error
        power = np.sum(history * history)
        weights += (step_size * error / (power + 1e-12)) * history
    return residual


def dwt_denoise(ecg, fs: float, wavelet: str = "sym4") -> np.ndarray:
    """Soft-threshold high-frequency DWT details using robust MAD noise estimates.

    Bands with a nominal upper edge above 40 Hz are considered. A detail band
    overlapping the ECG passband receives a smaller threshold. Lower-frequency
    details and the approximation are kept so this remains a separate comparison.
    """
    import pywt

    values = _trace(ecg)
    fs = _sampling_rate(fs)
    if fs <= 80:
        raise ValueError("This DWT policy needs a Nyquist frequency above 40 Hz.")
    family = pywt.Wavelet(wavelet)
    highest_level = pywt.dwt_max_level(values.size, family.dec_len)
    if highest_level == 0:
        raise ValueError(f"Trace is too short for a {wavelet} decomposition.")
    target_levels = max(1, math.ceil(math.log2(fs / 40)) - 1)
    level_count = min(target_levels, highest_level)
    coefficients = pywt.wavedec(values, family, mode="symmetric", level=level_count)
    result = [coefficients[0]]
    for level, detail in zip(range(level_count, 0, -1), coefficients[1:], strict=True):
        centered = detail - np.median(detail)
        noise_sigma = np.median(np.abs(centered)) / 0.67448975
        lower_edge = fs / (2 ** (level + 1))
        strength = 0.65 if lower_edge >= 40 else 0.35
        threshold = strength * noise_sigma * math.sqrt(2 * math.log(detail.size))
        result.append(pywt.threshold(detail, threshold, mode="soft") if threshold else detail)
    reconstruction = pywt.waverec(result, family, mode="symmetric")
    return reconstruction[:values.size]


def filter_ecg(ecg, fs: float, notch_hz: float | None = 50.0) -> np.ndarray:
    """Apply the default offline chain, with an optional notch before band-pass."""
    values = ecg if notch_hz is None else notch_filter(ecg, fs, frequency=notch_hz)
    return bandpass_filter(values, fs)
