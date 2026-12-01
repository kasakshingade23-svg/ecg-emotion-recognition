"""Local dashboard for the ECG-based arousal and valence research project."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from app_support import (
    HRV_STATS,
    QUADRANTS,
    SCALE_TO_MV,
    analyze_ecg,
    format_feature,
    hrv_figure,
    make_pdf,
    quadrant_figure,
    read_upload,
    signal_figure,
)


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


@st.cache_resource(max_entries=2)
def load_model(path: str, modified: int) -> dict:
    """Load only the project-provided estimator, never a user upload."""
    bundle = joblib.load(path)
    required = {"model", "feature_columns", "classes", "window_seconds"}
    if not isinstance(bundle, dict) or not required <= bundle.keys():
        raise ValueError("The installed model bundle is missing required prediction fields.")
    if set(str(label) for label in bundle["classes"]) != set(QUADRANTS):
        raise ValueError("The installed model needs all four arousal–valence quadrants.")
    return bundle


@st.cache_data(max_entries=2)
def load_sample(path: str, modified: int, metadata_modified: int):
    sample = Path(path)
    if sample.is_file():
        with np.load(sample, allow_pickle=False) as arrays:
            ecg, fs = np.asarray(arrays["ecg"], dtype=float).reshape(-1), float(arrays["fs"].item())
        metadata_path = sample.with_name("sample_metadata.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        return ecg, fs, metadata
    from benchmark import make_clean_ecg

    fs = 256.0
    clean, _ = make_clean_ecg(fs, 45.0, 2026)
    time = np.arange(len(clean)) / fs
    ecg = clean + 0.055 * np.sin(2 * np.pi * 50 * time) + 0.08 * np.sin(2 * np.pi * 0.22 * time)
    return ecg, fs, {"source": "Synthetic demonstration", "kind": "synthetic", "units": "mV", "notch_hz": 50.0}


def modified_time(path: Path) -> int:
    return path.stat().st_mtime_ns if path.is_file() else 0


def read_source():
    """Return the selected waveform, processing options, and stable run identity."""
    with st.sidebar:
        st.header("ECG input")
        mode = st.radio("Recording source", ("Example recording", "Upload ECG"))
        if mode == "Example recording":
            sample_path = ARTIFACTS / "sample.npz"
            sample_modified = modified_time(sample_path)
            metadata_modified = modified_time(ARTIFACTS / "sample_metadata.json")
            raw, fs, metadata = load_sample(str(sample_path), sample_modified, metadata_modified)
            source = metadata.get("source", "Project example")
            unit = metadata.get("units", "mV")
            notch = {"Off": None, "50 Hz": 50.0, "60 Hz": 60.0}
            default_notch = metadata.get("notch_hz", 50.0)
            notch_label = st.selectbox("Mains notch", tuple(notch), index=list(notch.values()).index(default_notch),
                                       key="example_notch")
            st.caption(f"{source} · {fs:g} Hz")
            return raw * SCALE_TO_MV[unit], fs, notch[notch_label], source, metadata, (
                mode, sample_modified, metadata_modified, notch_label
            )

        upload = st.file_uploader("Choose an ECG file", type=["csv", "mat"], key="ecg_upload",
                                  help="CSV with an ECG column or a MAT file with an ecg variable.")
        if upload is None:
            st.caption("For CSV, a time_s column can supply the sampling rate. For MAT, include a scalar fs.")
            return None
        file_digest = hashlib.sha256(upload.getvalue()).hexdigest()
        cached = st.session_state.get("last_upload")
        if cached is None or cached[0] != file_digest:
            cached = (file_digest, read_upload(upload.getvalue(), Path(upload.name).suffix))
            st.session_state["last_upload"] = cached
        data = cached[1]
        lead = st.selectbox("ECG lead", tuple(data.channels), key=f"lead_{file_digest}")
        fs = st.number_input("Sampling rate (Hz)", min_value=81.0, step=1.0,
                             value=float(data.sampling_rate or 256.0), key=f"fs_{file_digest}")
        units = st.selectbox("Amplitude unit", tuple(SCALE_TO_MV))
        notch = {"50 Hz": 50.0, "60 Hz": 60.0, "Off": None}
        use_notch = st.selectbox("Mains notch", tuple(notch), key="upload_notch")
        st.caption("Set the sampling rate and amplitude unit to match your recording.")
        return data.channels[lead] * SCALE_TO_MV[units], fs, notch[use_notch], upload.name, {}, (
            mode, file_digest, lead, fs, units, use_notch
        )


def display_analysis(result, source: str, metadata: dict, bundle: dict | None, pdf: bytes | None, digest: str):
    duration = result.duration
    emotion, hr, intervals, variability = st.columns(4)
    emotion.metric("Estimated quadrant", result.quadrant or "Unavailable", border=True)
    hr.metric("Detected R-peaks", f"{len(result.peaks):,}", border=True)
    intervals.metric("Mean heart rate", format_feature(result.features, "mean_hr_bpm"), border=True)
    variability.metric("RMSSD", format_feature(result.features, "rmssd_ms"), border=True)
    rate_label = f"{result.raw_fs:g} Hz input"
    if result.fs != result.raw_fs:
        rate_label += f" · {result.fs:g} Hz analysis"
    st.caption(f"{source} · {rate_label} · {duration:.1f} s"
               + (f" · HRV segment starts at {result.feature_start:.1f} s" if result.feature_start is not None else ""))

    waveform_tab, hrv_tab, prediction_tab = st.tabs(
        ["ECG and R-peaks", "Heart rate variability", "Emotion estimate"],
        key="result_tab", on_change="rerun",
    )
    if waveform_tab.open:
        length, position = waveform_tab.columns([1, 3], vertical_alignment="bottom")
        chosen_span = length.selectbox("Waveform span", (4, 8, 15, 30), index=1,
                                       format_func=lambda seconds: f"{seconds} seconds")
        visible = min(float(chosen_span), duration)
        max_start = max(0.0, np.floor((duration - visible) * 10) / 10)
        start = position.slider("Start time (s)", 0.0, float(max_start), step=0.1,
                                key=f"zoom_{digest}") if max_start > 0 else 0.0
        waveform_tab.pyplot(signal_figure(result, start, visible), width="stretch",
                            alt="Raw and filtered ECG with detected R-peaks marked")

    if hrv_tab.open:
        hrv_tab.pyplot(hrv_figure(result), width="stretch", alt="Detected NN intervals over time and Poincaré diagram")
        if result.feature_start is not None:
            hrv_tab.caption(f"HRV values below use a {result.feature_seconds:.1f}-second segment "
                            f"starting at {result.feature_start:.1f} seconds.")
        hrv_tab.dataframe(pd.DataFrame(
            {"Feature": [label for label, _ in HRV_STATS.values()],
             "Value": [format_feature(result.features, key) for key in HRV_STATS]}
        ), hide_index=True, width="stretch", alt="Heart rate variability feature values")

    if prediction_tab.open:
        chart, detail = prediction_tab.columns([1.25, 1], vertical_alignment="center")
        chart.pyplot(quadrant_figure(result.probabilities), width="stretch",
                     alt="Arousal–valence map showing model probabilities by quadrant")
        with detail:
            if result.quadrant:
                label = QUADRANTS[result.quadrant][0]
                st.subheader(label)
                st.metric("Confidence score", f"{result.probabilities[result.quadrant]:.1%}")
                st.caption(f"{result.windows_used} of {result.windows_total} full windows used. The "
                           "displayed probability is an uncalibrated model score.")
                st.caption(f"Model · {bundle.get('model_name', 'Quadrant classifier')}")
                if bundle.get("dataset"):
                    st.caption(f"Training data · {bundle['dataset']}")
                recorded_label = metadata.get("label")
                if recorded_label and recorded_label in QUADRANTS:
                    st.caption(f"Recorded self-report · {recorded_label}")
            elif bundle:
                seconds = float(bundle["window_seconds"])
                st.info(f"Prediction needs a usable {seconds:g}-second window with detectable heartbeats.")
            else:
                st.info("Install the training output at artifacts/quadrant_model.joblib to enable predictions.")
            if metadata.get("kind") == "synthetic":
                st.caption("Synthetic ECG illustrates the workflow. It has no recorded emotion label.")
            if metadata.get("notes"):
                st.caption(metadata["notes"])
            if metadata.get("attribution"):
                st.caption(metadata["attribution"])
            st.caption("Research estimate from video-elicited self-reports. Different recording conditions can change results.")

    if pdf:
        st.download_button("Download PDF report", data=pdf, file_name="ecg-analysis.pdf",
                           mime="application/pdf", type="primary", on_click="ignore")


def main():
    st.set_page_config(page_title="ECG emotion recognition", page_icon=":material/monitor_heart:", layout="wide")
    st.title("ECG emotion recognition")
    st.write("Explore a single-lead ECG and estimate its video-elicited arousal–valence quadrant.")

    bundle_path = ARTIFACTS / "quadrant_model.joblib"
    bundle_stamp = modified_time(bundle_path)
    bundle = None
    if bundle_stamp:
        try:
            bundle = load_model(str(bundle_path), bundle_stamp)
        except (OSError, ImportError, ValueError, EOFError) as error:
            st.error(f"The model could not be loaded. {error}")

    try:
        selected = read_source()
    except (ValueError, OSError, UnicodeError, KeyError) as error:
        st.error(f"Unable to read the recording. {error}")
        return
    if selected is None:
        st.info("Upload an ECG recording or choose the example recording in the sidebar.")
        return
    raw, fs, notch, source, metadata, settings = selected
    run_key = (*settings, bundle_stamp)
    cached = st.session_state.get("last_analysis")
    must_run = settings[0] == "Example recording" or st.sidebar.button("Analyze ECG", type="primary",
                                                                      width="stretch", key="analyze_ecg")
    if cached is None or cached[0] != run_key:
        if not must_run:
            st.info("Confirm the ECG settings, then select Analyze ECG.")
            return
        try:
            with st.spinner("Filtering ECG and measuring heartbeat intervals"):
                analysis = analyze_ecg(raw, fs, notch, bundle)
                model_name = bundle.get("model_name", "Quadrant classifier") if bundle else ""
                notes = " ".join(str(metadata[key]) for key in ("notes", "attribution", "doi") if metadata.get(key))
                pdf = make_pdf(analysis, source, model_name, notes)
            cached = (run_key, analysis, pdf)
            st.session_state["last_analysis"] = cached
        except (ValueError, OSError, ImportError) as error:
            st.error(str(error))
            return
    run_digest = hashlib.sha256(repr(run_key).encode("utf-8")).hexdigest()[:12]
    display_analysis(cached[1], source, metadata, bundle, cached[2], run_digest)


if __name__ == "__main__":
    main()
