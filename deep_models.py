"""CPU-friendly single-lead waveform models for participant-grouped evaluation."""

from pathlib import Path
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy.signal import resample_poly


TRIAL_FIELDS = ["dataset", "subject_id", "trial_id"]


def load_waveforms(rows: pd.DataFrame, preprocessed: Path, raw: Path | None,
                   seconds: float, target_rate: int = 100) -> np.ndarray:
    """Extract identical accepted time spans from raw or filtered Phase 3 records."""
    source_root = preprocessed if raw is None else raw
    manifest_paths = None
    if raw is not None:
        source = pd.read_csv(raw / "manifest.csv", dtype=str, keep_default_na=False)
        if source.duplicated(TRIAL_FIELDS).any():
            raise ValueError("The raw manifest contains duplicate trial identities.")
        manifest_paths = source.set_index(TRIAL_FIELDS)["trace_path"].to_dict()

    length = round(seconds * target_rate)
    all_windows = np.zeros((len(rows), length), dtype=np.float32)
    for trial, records in rows.groupby(TRIAL_FIELDS, sort=False):
        path = records["trace_path"].iloc[0] if manifest_paths is None else manifest_paths.get(trial)
        if path is None:
            raise ValueError(f"Raw trace missing for {trial}.")
        source_path = (source_root / path).resolve()
        if not source_path.is_relative_to(source_root.resolve()):
            raise ValueError("Trace path leaves its export directory.")
        with np.load(source_path, allow_pickle=False) as trace:
            ecg, fs = np.asarray(trace["ecg"], dtype=float), float(trace["fs"].item())
        ratio = Fraction(target_rate / fs).limit_denominator(1000)
        for index, row in records.iterrows():
            if not np.isclose(fs, float(row["sampling_rate_hz"])):
                raise ValueError(f"Sampling rate differs between waveform and window manifest for {trial}.")
            start, stop = int(row["stimulus_start_sample"]), int(row["stimulus_stop_sample"])
            segment = ecg[start:stop]
            if start < 0 or segment.size != stop - start or not np.isfinite(segment).all():
                raise ValueError(f"Invalid waveform span for {trial}, samples {start} to {stop}.")
            segment = resample_poly(segment, ratio.numerator, ratio.denominator)
            if abs(segment.size - length) > 1:
                raise ValueError(f"Resampled window does not match the declared duration for {trial}.")
            if len(segment) < length:
                segment = np.pad(segment, (0, length - len(segment)), mode="edge")
            centered = segment[:length] - np.mean(segment[:length])
            all_windows[index] = centered / max(float(centered.std()), 1e-8)
    return all_windows


def train_predict_waveforms(architecture: str, train: np.ndarray, labels: np.ndarray,
                            test: np.ndarray, sample_weights: np.ndarray,
                            class_count: int, epochs: int, seed: int) -> np.ndarray:
    """Fit a fresh network on a single outer fold and return test probabilities."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    encoder = nn.Sequential(
        nn.Conv1d(1, 8, 9, stride=3, padding=4), nn.BatchNorm1d(8), nn.ReLU(), nn.MaxPool1d(3),
        nn.Conv1d(8, 16, 7, stride=2, padding=3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(3),
    )

    class WaveformNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.recurrent = nn.LSTM(16, 16, batch_first=True) if architecture == "CNN-LSTM" else None
            self.classifier = nn.Linear(16, class_count)

        def forward(self, signal):
            activations = self.encoder(signal)
            if self.recurrent is not None:
                _, (hidden, _) = self.recurrent(activations.transpose(1, 2))
                summary = hidden[-1]
            else:
                summary = activations.mean(dim=2)
            return self.classifier(summary)

    model = WaveformNet()
    train_data = TensorDataset(torch.from_numpy(train[:, None, :]), torch.as_tensor(labels, dtype=torch.long),
                               torch.as_tensor(sample_weights, dtype=torch.float32))
    loader = DataLoader(train_data, batch_size=32, shuffle=True, num_workers=0, generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(reduction="none")
    model.train()
    for _ in range(epochs):
        for signal, target, weight in loader:
            optimizer.zero_grad()
            loss = (criterion(model(signal), target) * weight).mean()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        batches = torch.from_numpy(test[:, None, :]).split(128)
        return torch.cat([model(batch).softmax(dim=1) for batch in batches]).numpy()
