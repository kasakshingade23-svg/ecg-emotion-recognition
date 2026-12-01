"""Verify the bundled model, a known-beat ECG, and the two upload formats."""

import io
from pathlib import Path
import unittest

import joblib
import numpy as np
from scipy.io import savemat

from app_support import analyze_ecg, make_pdf, read_upload
from benchmark import make_clean_ecg
from features import extract_features
from pan_tompkins import detect_r_peaks
from validate_qrs import match_peaks


PROJECT = Path(__file__).resolve().parents[1]


class FinalWorkflowTests(unittest.TestCase):
    def test_known_qrs_beats_and_hrv(self):
        ecg, reference = make_clean_ecg(256, 32, 2026)
        observed = detect_r_peaks(ecg, 256)
        scores = match_peaks(reference, observed, 256, tolerance_ms=100)
        self.assertGreaterEqual(scores['sensitivity'], 0.98)
        self.assertGreaterEqual(scores['precision'], 0.98)
        features = extract_features(ecg, 256, observed)
        self.assertTrue(60 < features['mean_hr_bpm'] < 90)
        self.assertTrue(np.isfinite(features['rmssd_ms']))

    def test_csv_and_mat_upload_parsers(self):
        data = np.arange(20) / 10
        text = 'time_s,ecg\n' + '\n'.join(f'{i / 256:.10f},{voltage}' for i, voltage in enumerate(data))
        csv_ecg = read_upload(text.encode(), '.csv')
        self.assertAlmostEqual(csv_ecg.sampling_rate, 256, places=4)
        np.testing.assert_allclose(csv_ecg.channels['ecg'], data)
        stored = io.BytesIO()
        savemat(stored, {'ecg': np.column_stack((data, data * 2)), 'fs': 256})
        mat_ecg = read_upload(stored.getvalue(), '.mat')
        self.assertEqual(mat_ecg.sampling_rate, 256)
        np.testing.assert_allclose(mat_ecg.channels['Lead 2'], data * 2)

    def test_packaged_model_and_report(self):
        artifacts = PROJECT / 'artifacts'
        bundle = joblib.load(artifacts / 'quadrant_model.joblib')
        with np.load(artifacts / 'sample.npz', allow_pickle=False) as sample:
            result = analyze_ecg(sample['ecg'], float(sample['fs']), None, bundle)
        self.assertEqual(set(result.probabilities), {'HAHV', 'HALV', 'LAHV', 'LALV'})
        self.assertAlmostEqual(sum(result.probabilities.values()), 1)
        self.assertGreater(result.windows_used, 0)
        report = make_pdf(result, 'Bundled sample', bundle['model_name'])
        self.assertTrue(report.startswith(b'%PDF'))
        self.assertTrue(report.rstrip().endswith(b'%%EOF'))


if __name__ == '__main__':
    unittest.main()
