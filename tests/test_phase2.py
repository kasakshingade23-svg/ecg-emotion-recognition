"""Exercise the Phase 2 public loader and export with synthetic release layouts."""

import csv
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from scipy.io import savemat

from data_loader import iter_trials, label_ratings, labels_for_trial, summarize_trial
from trial import Trial


PROJECT = Path(__file__).resolve().parents[1]


def cell_vector(items, *, column=False):
    """Keep MATLAB cells separate even when two payloads have the same shape."""
    cells = np.empty((len(items), 1) if column else (1, len(items)), dtype=object)
    cells.ravel()[:] = items
    return cells


def write_dreamer_fixture(path, *, missing_arousal=False):
    subjects = np.empty(
        (1, 2),
        dtype=[(field, object) for field in ("ECG", "ScoreArousal", "ScoreValence")],
    )
    for index, subject in enumerate(subjects[0]):
        offset = 100 * index
        samples = np.arange(18, dtype=float) + offset
        subject["ECG"] = {
            "stimuli": cell_vector(
                [np.column_stack((samples, samples + 20)), np.column_stack((samples, samples + 40))],
                column=True,
            ),
            "baseline": cell_vector(
                [np.column_stack((samples, samples - 20)), np.column_stack((samples, samples - 40))],
                column=True,
            ),
        }
        subject["ScoreArousal"] = np.array([[5.0], [3.0]])
        subject["ScoreValence"] = np.array([[1.0], [5.0]])

    if missing_arousal:
        subjects["ScoreArousal"][0, 0] = np.array([[5.0]])

    savemat(path, {"DREAMER": {"Data": subjects, "ECG_SamplingRate": 256}}, do_compression=True)


def write_amigos_fixture(path):
    # One empty trial between two valid signals checks that ratings stay aligned.
    first = np.zeros((680, 17))
    third = np.zeros((16, 690))
    first[:, 14] = 10 + np.arange(680)
    first[:, 15] = 20 + np.arange(680)
    third[14, :] = 30 + np.arange(690)
    third[15, :] = 40 + np.arange(690)
    empty = np.empty((0, 0))
    data = cell_vector([first, empty, third])
    ratings = cell_vector([np.array([7.5, 2.25, 5.0]), empty, np.array([3.5, 6.25, 5.0])])
    savemat(path, {"joined_data": data, "labels_selfassessment": ratings})


def write_peak_affect_fixture(root):
    ratings = root / "Ratings"
    physiology = root / "Physiology" / "Subset1" / "01"
    ratings.mkdir(parents=True)
    physiology.mkdir(parents=True)
    (ratings / "01.csv").write_text(
        "filename,emotion,valence,arousal\n"
        "01-06.mp4,1,4,4\n"
        "07-01.mp4,7,2,6\n"
        "01-02.mp4,1,4,4\n"
        "02-01.mp4,2,6,2\n",
        encoding="utf-8",
    )
    for name, ecg in {
        "01-01-06": [1.0, 2.0, 3.0],
        "01-07-01": [4.0, 5.0, 6.0],
        "01-01-02": [7.0, 8.0, 9.0],
        "01-02-01": [10.0, 11.0, 12.0],
    }.items():
        matrix = np.column_stack((np.arange(3) / 2000, np.full((3, 2), 9000), ecg, np.zeros((3, 2))))
        np.savetxt(
            physiology / f"{name}.csv", matrix, delimiter=",",
            header="Time,EMG_zyg,EMG_cor,ECG,Respiration,Events", comments="",
        )


class Phase2IntegrationTests(unittest.TestCase):
    def test_label_quadrants_midpoints_and_decimal_values(self):
        for arousal, valence, expected in (
            (5.1, 7, ("High", "High", "HAHV")),
            (8, 1.9, ("High", "Low", "HALV")),
            (4.9, 6, ("Low", "High", "LAHV")),
            (2, 4.9, ("Low", "Low", "LALV")),
            (5, 4.999, (None, "Low", None)),
            (1, 5, ("Low", None, None)),
            (5, 5, (None, None, None)),
        ):
            with self.subTest(arousal=arousal, valence=valence):
                result = label_ratings(arousal, valence, midpoint=5)
                self.assertEqual((result.arousal, result.valence, result.quadrant), expected)

    def test_dreamer_extracts_one_lead_and_preserves_rating_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            audio_video_mat = Path(directory) / "DREAMER.mat"
            write_dreamer_fixture(audio_video_mat)
            trials = list(iter_trials("dreamer", Path(directory), lead="2"))

        self.assertEqual(
            [(t.subject_id, t.trial_id) for t in trials],
            [("01", "01"), ("01", "02"), ("02", "01"), ("02", "02")],
        )
        first = trials[0]
        self.assertEqual((first.arousal, first.valence, first.fs), (5, 1, 256))
        np.testing.assert_array_equal(first.ecg, np.arange(18) + 20)
        np.testing.assert_array_equal(first.baseline_ecg, np.arange(18) - 20)
        np.testing.assert_array_equal(trials[2].ecg, np.arange(18) + 120)
        self.assertEqual(labels_for_trial(first).quadrant, "HALV")
        self.assertIsNone(labels_for_trial(trials[1]).arousal)
        self.assertEqual(labels_for_trial(trials[1]).valence, "High")

    def test_dreamer_rejects_an_unmatched_number_of_ratings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "DREAMER.mat"
            write_dreamer_fixture(path, missing_arousal=True)
            with self.assertRaises(ValueError):
                list(iter_trials("dreamer", path))

    def test_amigos_removes_fixation_and_preserves_trial_slots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            participant = root / "data_preprocessed" / "P01"
            participant.mkdir(parents=True)
            write_amigos_fixture(participant / "Data_Preprocessed_P01.mat")
            with warnings.catch_warnings(record=True):
                trials = list(iter_trials("amigos", root, lead="ECG2"))

        first, third = trials
        self.assertEqual((first.subject_id, first.trial_id, third.trial_id), ("P01", "01", "03"))
        self.assertEqual((first.arousal, first.valence, first.fs), (7.5, 2.25, 128))
        self.assertEqual((third.arousal, third.valence, third.fs), (3.5, 6.25, 128))
        self.assertEqual(first.lead, "ECG2")
        np.testing.assert_array_equal(first.baseline_ecg, np.arange(640) + 20)
        np.testing.assert_array_equal(first.ecg, np.arange(640, 680) + 20)
        np.testing.assert_array_equal(third.ecg, np.arange(640, 690) + 40)

    def test_peak_affect_joins_rating_and_uses_preceding_neutral_clip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_peak_affect_fixture(root)
            trials = {trial.stimulus_id: trial for trial in iter_trials("peakaffect", root)}

        self.assertEqual(set(trials), {"02-01", "07-01"})
        trial = trials["07-01"]
        self.assertEqual((trial.subject_id, trial.baseline_id, trial.fs), ("01", "01-06", 2000))
        self.assertEqual((trial.arousal, trial.valence, trial.units), (6, 2, "mV"))
        np.testing.assert_array_equal(trial.ecg, [4, 5, 6])
        np.testing.assert_array_equal(trial.baseline_ecg, [1, 2, 3])
        self.assertEqual(labels_for_trial(trial).quadrant, "HALV")

    def test_feature_deltas_use_matched_last_windows(self):
        trace = np.r_[99.0, 99.0, np.arange(1, 11, dtype=float) + 3.0]
        baseline = np.r_[-99.0, np.arange(1, 11, dtype=float)]
        trial = Trial(
            dataset="dreamer", subject_id="01", trial_id="01", ecg=trace,
            baseline_ecg=baseline, fs=10, arousal=4, valence=2, lead="test", units="mV",
        )
        summary = summarize_trial(trial, window_seconds=1)
        self.assertTrue(summary["baseline_eligible"])
        self.assertAlmostEqual(summary["stimulus_mean"], 8.5)
        self.assertAlmostEqual(summary["baseline_mean"], 5.5)
        self.assertAlmostEqual(summary["delta_mean"], 3.0)
        self.assertAlmostEqual(summary["delta_std"], 0.0)
        self.assertAlmostEqual(
            summary["delta_rms"], np.sqrt(np.mean(trace[-10:] ** 2)) - np.sqrt(np.mean(baseline[-10:] ** 2)),
        )
        too_long = summarize_trial(trial, window_seconds=1.2)
        self.assertFalse(too_long["baseline_eligible"])
        self.assertIsNone(too_long["delta_mean"])

    def test_export_cli_writes_aligned_manifest_and_npz(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "DREAMER.mat"
            output = root / "prepared"
            write_dreamer_fixture(source)
            completed = subprocess.run(
                [sys.executable, "-B", str(PROJECT / "data_loader.py"), "--dataset", "dreamer", "--input", str(source),
                 "--output", str(output)],
                cwd=PROJECT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            with (output / "manifest.csv").open(newline="", encoding="utf-8") as csv_file:
                rows = list(csv.DictReader(csv_file))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["quadrant_label"], "HALV")
            self.assertEqual(rows[1]["arousal_label"], "")
            self.assertEqual(rows[1]["valence_label"], "High")
            self.assertEqual(rows[0]["delta_mean"], "")
            paths = {row["trace_path"] for row in rows}
            self.assertEqual(len(paths), 4)
            with np.load(output / rows[0]["trace_path"], allow_pickle=False) as data:
                self.assertEqual(float(data["fs"]), 256)
                np.testing.assert_array_equal(data["ecg"], np.arange(18))
                np.testing.assert_array_equal(data["baseline_ecg"], np.arange(18))


if __name__ == "__main__":
    unittest.main()
