# ECG-Based Emotion Recognition

This project estimates a viewer's self-reported arousal and valence from one ECG lead during an audiovisual stimulus. It includes a local Streamlit app, a fitted quadrant model, a public example recording, measured results, and final-review material.

## Open the app on Windows

1. Extract the entire ZIP and open the extracted `ecg-emotion-final` folder. Keep its subfolders together.
2. Double-click **`run_app.cmd`**. The project was verified with Python 3.13. The first launch uses an internet connection to create a local virtual environment and install the app dependencies.
3. The launcher automatically selects a free local port. If a browser tab does not open, copy the URL printed in the command window into your browser. The example ECG is selected on startup. Choose **Emotion estimate** to see its quadrant and model probability, or choose **Download PDF report** to save the analysis.

From Windows Command Prompt, you can run the same launcher with `run_app.cmd` from this directory. To stop the local server, press **Ctrl+C** in the terminal.

To run the package's automated checks after setup, use `.venv\Scripts\python.exe -B -m unittest discover -s tests -v` from the project directory.

### Analyze an ECG file

Choose **Upload ECG**, select the lead and sampling rate, set the voltage unit and notch, then select **Analyze ECG**.

- A CSV can contain an `ecg` column and optional `time_s` timestamps. The app also accepts a numeric column without a header. Set the sampling rate explicitly when timestamps are missing.
- A MATLAB file can contain `ecg` as one vector or a small matrix of leads and `fs` as a scalar. Use a SciPy-readable MAT version such as v7. A complete DREAMER archive should first go through `data_loader.py`.
- The model uses complete 30-second windows with usable RR intervals. A shorter trace can still show the waveform and available beat information. The uploaded sampling rate and amplitude unit affect both the displayed analysis and the estimate.

The packed example is a resampled Lead II recording from PeakAffectDS participant 01, stimulus 06-01. The viewer rated both arousal and valence 5/7, giving a recorded HAHV label. The participant is in the fitting cohort. This sample illustrates the interface and report, and the independent result comes from the held-out-participant predictions in `results/evaluation`. The app probability is uncalibrated. [PeakAffectDS download](https://doi.org/10.5281/zenodo.6403363) · [Lab attribution and academic data terms](https://affectivedatascience.com/datasets)

## Reproduce the analysis

The training experiment uses the first two PeakAffectDS physiology archives, covering participants 01–20. Download `Raw_Perceptual_01-51.zip`, `Raw_PID_01-10.zip`, and `Raw_PID_11-20.zip` into a folder called `data` under the project root. Run the rest from **Command Prompt**. Use new output directories if you have run these commands before. [Official PeakAffectDS archive](https://zenodo.org/records/6403363)

```cmd
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe prepare_data.py --ratings-zip data\Raw_Perceptual_01-51.zip --recordings-zip data\Raw_PID_01-10.zip data\Raw_PID_11-20.zip --output runs\peak_256
.venv\Scripts\python.exe preprocessing.py --input runs\peak_256 --output runs\filtered
.venv\Scripts\python.exe features.py --input runs\filtered --output runs\features.csv --seconds 30
.venv\Scripts\python.exe models.py --features runs\features.csv --preprocessed runs\filtered --raw runs\peak_256 --output runs\evaluation --epochs 4 --baseline-ablation
```

`prepare_data.py` can also read extracted inputs with `--input`. DREAMER needs approved access to its original `.mat`. AMIGOS support covers its common aligned short-video preprocessed release following the authors' academic agreement. Use `--dataset dreamer` or `--dataset amigos`. Each release uses its own label midpoint and adapter. [DREAMER data access](https://zenodo.org/records/546113) · [AMIGOS study](https://arxiv.org/abs/1702.02510)

### Signal and beat checks

The benchmark creates a clean synthetic signal, injects four noise cases at 5 dB input SNR, and compares their reconstruction with a fixed scoring interval. The QRS script can use those known synthetic peaks, local MIT-BIH `.hea`, `.dat`, and `.atr` records, and the packaged PeakAffectDS ECG for library agreement. The final annotated check used records 100, 103, 119, 200, and 202. [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)

```cmd
.venv\Scripts\python.exe benchmark.py --output runs\denoising
.venv\Scripts\python.exe validate_qrs.py --synthetic runs\denoising\benchmark_signals.npz --mit-dir data\mitdb --records 100 103 119 200 202 --peakaffect artifacts\sample.npz --output runs\qrs
```

## What the results files mean

| Path | What it contains |
|---|---|
| `results/denoising` | Noise comparison, Welch voltage spectra, and downloadable synthetic arrays. |
| `results/qrs` | Stage figure and reference-based detection performance. PeakAffectDS comparisons are agreement with NeuroKit2. |
| `results/peakaffect_features.csv` | One row per 30-second window with labels, feature values, and matched neutral feature deltas. Sparse spectral columns reflect duration and beat-quality rules. Rebuild the Phase 2/3 exports to obtain the indexed waveform files used in training. |
| `results/evaluation/model_comparison.csv` | Trial-level accuracy, precision, recall, macro-F1, and ROC-AUC for the binary and four-quadrant tasks. |
| `results/evaluation/predictions.csv` | Test probabilities and labels with their task, participant, trial, and fold. |
| `results/evaluation/plots` | Confusion matrices, ROC curves, feature importance, and SHAP where supported. |
| `results/evaluation/baseline_ablation.csv` | Paired random-forest comparison of stimulus features and matched neutral deltas. |
| `documentation` | University report, four-page IEEE-style manuscript, 15-slide outline, viva guide, and sample analysis PDF. |

Phase 4 uses beat intervals for HRV and the voltage waveform for morphology and discrete wavelet energies. Conventional VLF, LF, and HF HRV estimates require longer intervals than the 30-second classifier window. The feature code leaves those entries blank where the relevant duration or quality check fails. The model uses fold-local selection and pools probabilities across windows within a trial. The held-out-participant evaluation estimates generalization on the same study protocol, where some stimuli may be shared across participants.

### File credits

* Sample ECG by Greene, Livingstone, and Szymanski (2022), PeakAffectDS, version 1.0. The package sample was resampled to 256 Hz. The example recording is distributed for academic use under the lab's stated [CC BY-NC-SA 4.0 terms](https://creativecommons.org/licenses/by-nc-sa/4.0/). [Source dataset](https://doi.org/10.5281/zenodo.6403363)
* The Pan–Tompkins implementation follows the algorithmic stages of the original QRS paper, adapted for offline, sampling-rate-aware processing. [Pan and Tompkins](https://doi.org/10.1109/TBME.1985.325532)
