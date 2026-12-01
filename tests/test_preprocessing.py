"""Exercise the filters, reference assumptions, and Phase 2 integration."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from denoising import bandpass_filter, dwt_denoise, lms_filter, mains_reference, notch_filter, remove_baseline_wander
from preprocessing import export_preprocessed, preprocess_trace, window_bounds


def tone_amplitude(values: np.ndarray, fs: float, frequency: float, trim: int) -> float:
    times = np.arange(trim, values.size - trim) / fs
    reference = np.exp(-2j * np.pi * frequency * times)
    return float(2 * abs(values[trim:-trim] @ reference) / times.size)


class FilterTests(unittest.TestCase):
    def setUp(self):
        self.fs = 256
        self.time = np.arange(20 * self.fs) / self.fs
        self.clean = np.sin(2 * np.pi * 12 * self.time)
        self.mains = np.sin(2 * np.pi * 50 * self.time)
        self.drift = np.sin(2 * np.pi * 0.2 * self.time)

    def test_bandpass_attenuates_low_and_high_frequency_components(self):
        result = bandpass_filter(self.clean + self.drift + self.mains, self.fs)
        self.assertGreater(tone_amplitude(result, self.fs, 12, 5 * self.fs), 0.95)
        self.assertLess(tone_amplitude(result, self.fs, 0.2, 5 * self.fs), 0.02)
        self.assertLess(tone_amplitude(result, self.fs, 50, 5 * self.fs), 0.16)

    def test_notch_and_reference_lms_attenuate_50_hz(self):
        observed = self.clean + 0.4 * self.mains
        for result in (notch_filter(observed, self.fs),
                       lms_filter(observed, mains_reference(observed.size, self.fs))):
            self.assertLess(tone_amplitude(result, self.fs, 50, 5 * self.fs), 0.03)
            self.assertGreater(tone_amplitude(result, self.fs, 12, 5 * self.fs), 0.85)

    def test_baseline_removal_and_wavelet_length(self):
        corrected = remove_baseline_wander(self.clean + self.drift, self.fs)
        self.assertLess(tone_amplitude(corrected, self.fs, 0.2, 5 * self.fs), 0.15)
        trace = (self.clean + self.mains)[:-1]
        wavelet = dwt_denoise(trace, self.fs)
        self.assertEqual(wavelet.shape, trace.shape)
        self.assertTrue(np.isfinite(wavelet).all())

    def test_preprocess_keeps_gap_and_discards_tiny_runs(self):
        trace = self.clean.copy()
        trace[12:40] = np.nan
        trace[2 * self.fs] = np.inf
        filtered = preprocess_trace(trace, self.fs)
        self.assertEqual(filtered.shape, trace.shape)
        self.assertTrue(np.isnan(filtered[:40]).all())
        self.assertTrue(np.isnan(filtered[2 * self.fs]))
        self.assertTrue(np.isfinite(filtered[2 * self.fs + 1:]).all())


class SegmentationTests(unittest.TestCase):
    def test_full_windows_overlap_without_padding(self):
        self.assertEqual(list(window_bounds(29, 1, 10)), [(0, 10), (5, 15), (10, 20), (15, 25)])
        self.assertEqual(list(window_bounds(10, 1, 10)), [(0, 10)])
        self.assertFalse(list(window_bounds(9, 1, 10)))
        with self.assertRaises(ValueError):
            list(window_bounds(20, 1, 10, 1.0))

    def test_export_preserves_group_labels_and_valid_baseline_indices(self):
        fs = 128
        duration = 65
        baseline = np.sin(2 * np.pi * 8 * np.arange(35 * fs) / fs)
        ecg = np.sin(2 * np.pi * 10 * np.arange(duration * fs) / fs)
        ecg[31 * fs] = np.nan
        metadata = {"dataset": "peakaffect", "subject_id": "01", "trial_id": "03", "lead": "Lead II",
                    "arousal_label": "High", "valence_label": "Low", "quadrant_label": "HALV",
                    "sampling_rate_hz": fs, "trace_path": "traces/000001.npz"}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input"
            (source / "traces").mkdir(parents=True)
            np.savez_compressed(source / metadata["trace_path"], ecg=ecg, baseline_ecg=baseline, fs=fs)
            with (source / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(metadata))
                writer.writeheader()
                writer.writerow(metadata)
            output = root / "output"
            audit = export_preprocessed(source, output)
            self.assertEqual(audit["durations_seconds"]["30"]["accepted"], 1)
            self.assertEqual(audit["durations_seconds"]["30"]["rejected_invalid"], 2)
            self.assertEqual(audit["durations_seconds"]["60"]["accepted"], 0)
            with (output / "windows.csv").open(encoding="utf-8", newline="") as stream:
                window = next(row for row in csv.DictReader(stream) if float(row["requested_seconds"]) == 30)
            with (output / "trials.csv").open(encoding="utf-8", newline="") as stream:
                trial = next(csv.DictReader(stream))
            self.assertEqual(trial["notch_hz"], "")
            self.assertEqual((window["subject_id"], window["trial_id"], window["quadrant_label"]), ("01", "03", "HALV"))
            self.assertEqual(int(window["stimulus_start_sample"]), 0)
            self.assertEqual(int(window["stimulus_stop_sample"]), 30 * fs)
            self.assertEqual(int(window["baseline_start_sample"]), 5 * fs)
            self.assertEqual(int(window["baseline_stop_sample"]), 35 * fs)
            with np.load(output / window["trace_path"], allow_pickle=False) as traces:
                self.assertTrue(np.isnan(traces["ecg"][31 * fs]))
                self.assertEqual(traces["ecg"].size, ecg.size)
                self.assertEqual(traces["baseline_ecg"].size, baseline.size)


if __name__ == "__main__":
    unittest.main()
