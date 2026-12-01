"""Compare ECG denoisers on a reproducible clean-reference experiment."""

import argparse
import csv
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from denoising import (
    bandpass_filter,
    dwt_denoise,
    filter_ecg,
    lms_filter,
    mains_reference,
    notch_filter,
    remove_baseline_wander,
)


EDGE_SECONDS = 5.0
CASE_NAMES = {
    "baseline_wander": "Baseline wander",
    "mains_50_hz": "50 Hz mains",
    "burst_emg": "Burst EMG",
    "combined": "Combined noise",
}
METHOD_NAMES = {
    "raw": "Noisy input",
    "butterworth": "Butterworth",
    "notch_50_hz": "50 Hz notch",
    "baseline_removal": "Baseline removal",
    "nlms_mains": "LMS (50 Hz ref.)",
    "dwt": "DWT",
    "notch_plus_bandpass": "Notch + band-pass",
}
PALETTE = ("#007681", "#aa3951", "#937019", "#514ca3")


def make_clean_ecg(fs: float, seconds: float,
                   seed: int | np.random.SeedSequence) -> tuple[np.ndarray, np.ndarray]:
    """Return a Gaussian P-QRS-T teaching signal in mV and labeled R samples."""
    rng = np.random.default_rng(seed)
    samples = round(fs * seconds)
    clean = np.zeros(samples)
    # Center relative to R, width, and amplitude in seconds, seconds, and mV.
    morphology = ((-0.19, 0.026, 0.12), (-0.029, 0.009, -0.16),
                  (0.0, 0.013, 1.05), (0.031, 0.011, -0.24), (0.255, 0.061, 0.27))
    peaks = []
    peak_time = 0.55
    while peak_time < seconds - 0.40:
        start = max(0, round((peak_time - 0.38) * fs))
        stop = min(samples, round((peak_time + 0.55) * fs) + 1)
        relative_time = np.arange(start, stop) / fs - peak_time
        amplitude = 1.0 + 0.055 * np.sin(2 * np.pi * 0.08 * peak_time)
        for offset, width, height in morphology:
            clean[start:stop] += amplitude * height * np.exp(-0.5 * ((relative_time - offset) / width) ** 2)
        peaks.append(round(peak_time * fs))
        interval = 0.83 + 0.075 * np.sin(2 * np.pi * 0.13 * peak_time) + rng.normal(0.0, 0.016)
        peak_time += interval
    search = max(1, round(0.02 * fs))
    peak_samples = np.array([peak - search + np.argmax(clean[peak - search:peak + search + 1])
                             for peak in peaks], dtype=np.int64)
    return clean, peak_samples


def make_noise_cases(fs: float, clean: np.ndarray, score: slice,
                     input_snr_db: float, seed: int | np.random.SeedSequence) -> dict[str, np.ndarray]:
    """Inject three distinct noise sources plus an equal-power mixture."""
    rng = np.random.default_rng(seed)
    time = np.arange(clean.size) / fs
    drift = np.sin(2 * np.pi * 0.19 * time) + 0.42 * np.sin(2 * np.pi * 0.34 * time + 0.8)
    mains = (0.85 + 0.15 * np.sin(2 * np.pi * 0.18 * time)) * np.sin(2 * np.pi * 50 * time + 0.7)

    # Broad-band bursts overlap the ECG passband, as real EMG often does.
    emg_sos = butter(3, (20.0, min(95.0, 0.45 * fs)), btype="bandpass", fs=fs, output="sos")
    emg = sosfiltfilt(emg_sos, rng.standard_normal(clean.size))
    activity = np.full(clean.size, 0.09)
    for center in np.arange(3.0, time[-1], 3.6):
        center += rng.uniform(-0.65, 0.65)
        width = rng.uniform(0.16, 0.48)
        activity += rng.uniform(0.45, 1.2) * np.exp(-0.5 * ((time - center) / width) ** 2)
    emg *= activity

    def unit_rms(values: np.ndarray) -> np.ndarray:
        return values / np.sqrt(np.mean(values[score] ** 2))

    components = {
        "baseline_wander": unit_rms(drift),
        "mains_50_hz": unit_rms(mains),
        "burst_emg": unit_rms(emg),
    }
    components["combined"] = unit_rms(sum(components.values()))
    noise_rms = np.sqrt(np.mean(clean[score] ** 2)) * 10 ** (-input_snr_db / 20)
    return {name: clean + noise_rms * values for name, values in components.items()}


def reference_metrics(reference: np.ndarray, estimate: np.ndarray) -> tuple[float, float]:
    """Return unshifted SNR and RMSE against the same clean-reference samples."""
    if reference.shape != estimate.shape or reference.ndim != 1 or not reference.size:
        raise ValueError("The reference and estimate must be nonempty, aligned 1-D arrays.")
    power = float(np.mean(reference ** 2))
    if power <= 0 or not np.isfinite(power) or not np.isfinite(estimate).all():
        raise ValueError("Metrics require finite estimates and finite, positive reference power.")
    error_power = float(np.mean((estimate - reference) ** 2))
    snr_db = np.inf if error_power == 0 else 10 * np.log10(power / error_power)
    return float(snr_db), float(np.sqrt(error_power))


def _filter_cases(noisy: np.ndarray, fs: float, reference: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "raw": noisy,
        "butterworth": bandpass_filter(noisy, fs),
        "notch_50_hz": notch_filter(noisy, fs),
        "baseline_removal": remove_baseline_wander(noisy, fs),
        "nlms_mains": lms_filter(noisy, reference, taps=1, step_size=0.025),
        "dwt": dwt_denoise(noisy, fs),
        "notch_plus_bandpass": filter_ecg(noisy, fs, notch_hz=50.0),
    }


def _plot_waveforms(path: Path, fs: float, score: slice, clean: np.ndarray,
                    estimates: dict[str, np.ndarray]) -> None:
    # The zoom begins at a fixed offset inside the scored interval for any seed/case.
    start = score.start + round(fs)
    stop = start + round(2.0 * fs)
    time = np.arange(start, stop) / fs
    grid = 2, 4
    figure, axes = plt.subplots(*grid, figsize=(14, 6.2), sharex=True, sharey=True, layout="constrained")
    for axis, (method, estimate) in zip(axes.flat, estimates.items()):
        axis.plot(time, clean[start:stop], color="#222b36", lw=1.1, alpha=0.8, label="Clean reference")
        axis.plot(time, estimate[start:stop], color="#007681", lw=1.15, label="Estimate")
        axis.set_title(METHOD_NAMES[method], fontsize=11, loc="left")
        axis.grid(alpha=0.17)
        axis.margins(x=0)
    axes.flat[-1].set_axis_off()
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    figure.supxlabel("Time (s)")
    figure.supylabel("ECG amplitude (mV)")
    figure.suptitle("Combined-noise waveform comparison", fontsize=15, fontweight="bold")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _plot_spectra(path: Path, fs: float, score: slice, clean: np.ndarray,
                  estimates: dict[str, dict[str, np.ndarray]]) -> None:
    relevant = {
        "baseline_wander": ("raw", "baseline_removal", "butterworth"),
        "mains_50_hz": ("raw", "notch_50_hz", "nlms_mains"),
        "burst_emg": ("raw", "dwt", "butterworth"),
        "combined": ("raw", "notch_plus_bandpass", "dwt"),
    }
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.2), sharey=True, layout="constrained")
    duration_samples = min(round(8 * fs), score.stop - score.start)
    peak_db = -np.inf
    for axis, (case, methods) in zip(axes.flat, relevant.items(), strict=True):
        upper_hz = 3 if case == "baseline_wander" else min(100, fs / 2)
        lines = [("Clean reference", clean)]
        lines.extend((METHOD_NAMES[key], estimates[case][key]) for key in methods)
        for (label, values), color in zip(lines, PALETTE, strict=True):
            hz, density = welch(values[score], fs=fs, nperseg=duration_samples, window="hann")
            density_db = 10 * np.log10(np.maximum(density, 1e-16))
            peak_db = max(peak_db, float(np.max(density_db[hz <= upper_hz])))
            axis.plot(hz, density_db, lw=1.1, label=label, color=color)
        if case in {"mains_50_hz", "combined"}:
            axis.axvline(50, color="#506070", ls=":", lw=1, alpha=0.7)
        axis.set_xlim(0, upper_hz)
        title = f"{CASE_NAMES[case]} (0–3 Hz detail)" if case == "baseline_wander" else CASE_NAMES[case]
        axis.set_title(title, loc="left", fontsize=11)
        axis.grid(alpha=0.17)
        legend_location = "lower right" if case == "baseline_wander" else "upper right"
        axis.legend(frameon=False, fontsize=8, loc=legend_location)
    axes.flat[0].set_ylim(-115, max(-8, peak_db + 4))
    figure.supxlabel("Frequency (Hz)")
    figure.supylabel("Welch power spectral density (dB re 1 mV²/Hz)")
    figure.suptitle("ECG waveform power spectra", fontsize=15, fontweight="bold")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _plot_metrics(path: Path, rows: list[dict]) -> None:
    lookup = {(row["noise_case"], row["method"]): row for row in rows}
    methods = list(METHOD_NAMES)
    positions = np.arange(len(methods))
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.0), layout="constrained")
    for case, color, marker in zip(CASE_NAMES, PALETTE, ("o", "s", "^", "D"), strict=True):
        for axis, metric in zip(axes, ("snr_improvement_db", "rmse_mv"), strict=True):
            values = [lookup[case, method][metric] for method in methods]
            axis.plot(positions, values, marker=marker, markersize=4.8, color=color,
                      lw=1.25, label=CASE_NAMES[case])
    axes[0].axhline(0, color="#506070", ls=":", lw=1)
    axes[0].set_ylabel("SNR improvement (dB), higher is better")
    axes[1].set_ylabel("RMSE (mV), lower is better")
    axes[1].legend(frameon=False, fontsize=9)
    for axis in axes:
        axis.set_xticks(positions, [METHOD_NAMES[method] for method in methods], rotation=32, ha="right")
        axis.grid(axis="y", alpha=0.20)
    figure.suptitle("Denoising metrics against the known clean ECG", fontsize=15, fontweight="bold")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def run_benchmark(output_dir: Path, fs: float = 256.0, seconds: float = 60.0,
                  input_snr_db: float = 5.0, seed: int = 2026) -> list[dict]:
    """Generate plots and metrics. Use the same 5 s trim for every scored trace."""
    if not np.isfinite(fs) or fs <= 100:
        raise ValueError("Use a sampling rate above 100 Hz so 50 Hz is below Nyquist.")
    if not np.isfinite(seconds) or seconds < 2 * EDGE_SECONDS + 4:
        raise ValueError("Use at least 14 seconds for the fixed edge trim and waveform zoom.")
    if not np.isfinite(input_snr_db) or not -40 <= input_snr_db <= 80:
        raise ValueError("Input SNR must be finite and between -40 and 80 dB.")
    if seed < 0:
        raise ValueError("Random seed must be nonnegative.")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Benchmark output already exists: {output_dir}. Choose a fresh directory.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    ecg_seed, noise_seed = np.random.SeedSequence(seed).spawn(2)
    clean, peaks = make_clean_ecg(fs, seconds, ecg_seed)
    edge = round(EDGE_SECONDS * fs)
    score = slice(edge, clean.size - edge)
    cases = make_noise_cases(fs, clean, score, input_snr_db, noise_seed)
    reference = mains_reference(clean.size, fs, frequency=50.0)
    estimates = {case: _filter_cases(noisy, fs, reference) for case, noisy in cases.items()}

    rows = []
    for case, methods in estimates.items():
        observed_input_snr, _ = reference_metrics(clean[score], methods["raw"][score])
        for method, estimate in methods.items():
            output_snr, rmse = reference_metrics(clean[score], estimate[score])
            rows.append({"noise_case": case, "method": method, "input_snr_db": observed_input_snr,
                         "output_snr_db": output_snr, "snr_improvement_db": output_snr - observed_input_snr,
                         "rmse_mv": rmse, "sampling_rate_hz": fs, "seed": seed,
                         "score_start_sample": score.start, "score_end_sample_exclusive": score.stop})

    with tempfile.TemporaryDirectory(prefix=".benchmark-", dir=output_dir.parent) as directory:
        stage = Path(directory) / "results"
        stage.mkdir()
        with (stage / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(stage / "benchmark_signals.npz", clean_ecg=clean, r_peak_samples=peaks,
                            fs=fs, score_start_sample=score.start, score_end_sample_exclusive=score.stop,
                            **{f"noisy_{case}": values for case, values in cases.items()})
        _plot_waveforms(stage / "waveform_comparison.png", fs, score, clean, estimates["combined"])
        _plot_spectra(stage / "ecg_spectrum.png", fs, score, clean, estimates)
        _plot_metrics(stage / "metric_comparison.png", rows)
        stage.rename(output_dir)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory for plots and metrics")
    parser.add_argument("--fs", type=float, default=256.0, help="Sample rate in Hz (default 256)")
    parser.add_argument("--seconds", type=float, default=60.0, help="Simulation duration (default 60)")
    parser.add_argument("--input-snr-db", type=float, default=5.0, help="Target input SNR (default 5 dB)")
    parser.add_argument("--seed", type=int, default=2026, help="Reproducible random seed (default 2026)")
    args = parser.parse_args()
    try:
        rows = run_benchmark(args.output, args.fs, args.seconds, args.input_snr_db, args.seed)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Benchmark error: {error}\n")
    print(f"Wrote {len(rows)} denoising score rows and three plots to {args.output}")


if __name__ == "__main__":
    main()
