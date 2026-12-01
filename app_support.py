"""ECG input, inference, figures, and report helpers for the local Streamlit app."""

import csv
import io
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from scipy.io import loadmat
from scipy.io.matlab import MatReadError
from scipy.signal import resample_poly

from features import extract_features, nn_intervals
from pan_tompkins import detect_r_peaks
from preprocessing import preprocess_trace, window_bounds


QUADRANTS = {
    "HALV": ("High arousal / Low valence", -0.5, 0.5),
    "HAHV": ("High arousal / High valence", 0.5, 0.5),
    "LALV": ("Low arousal / Low valence", -0.5, -0.5),
    "LAHV": ("Low arousal / High valence", 0.5, -0.5),
}
HRV_STATS = {
    "mean_hr_bpm": ("Mean heart rate", "bpm"),
    "mean_rr_ms": ("Mean NN interval", "ms"),
    "sdnn_ms": ("SDNN", "ms"),
    "rmssd_ms": ("RMSSD", "ms"),
    "pnn50": ("pNN50", "%"),
    "sd1_ms": ("Poincaré SD1", "ms"),
    "sd2_ms": ("Poincaré SD2", "ms"),
}
SCALE_TO_MV = {"mV": 1.0, "µV": 0.001, "V": 1000.0}
INK = "#152b38"
MUTED = "#637882"
TEAL = "#087d78"
ORANGE = "#b44b36"
GRID = "#dce7e9"


@dataclass(frozen=True)
class UploadedECG:
    channels: dict[str, np.ndarray]
    sampling_rate: float | None


@dataclass(frozen=True)
class Analysis:
    raw: np.ndarray
    raw_fs: float
    filtered: np.ndarray
    fs: float
    peaks: np.ndarray
    rr_time: np.ndarray
    rr_ms: np.ndarray
    features: dict[str, float]
    feature_start: float | None
    feature_seconds: float | None
    probabilities: dict[str, float]
    windows_used: int
    windows_total: int

    @property
    def quadrant(self) -> str | None:
        return max(self.probabilities, key=self.probabilities.get) if self.probabilities else None

    @property
    def duration(self) -> float:
        return len(self.raw) / self.raw_fs


def _as_rate(value) -> float | None:
    vector = np.asarray(value)
    if vector.size != 1 or np.iscomplexobj(vector):
        return None
    try:
        rate = float(vector.item())
    except (ValueError, TypeError):
        return None
    return rate if math.isfinite(rate) and rate > 80 else None


def _is_number(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return not value.strip()
    return True


def _read_csv(payload: bytes) -> UploadedECG:
    source = payload.decode("utf-8-sig")
    initial = next((row for row in source.splitlines() if row.strip()), "")
    delimiter = max((",", ";", "\t"), key=initial.count)
    initial_fields = next(csv.reader([initial], delimiter=delimiter))
    has_header = not all(_is_number(value) for value in initial_fields)
    data = pd.read_csv(io.StringIO(source), sep=delimiter, header=0 if has_header else None)
    fs = None
    channels = {}
    for index, (name, column) in enumerate(data.items(), start=1):
        label = str(name).strip() if has_header else f"Column {index}"
        key = label.casefold().replace(" ", "_")
        curve = pd.to_numeric(column, errors="coerce").to_numpy(dtype=float)
        if key in {"time", "time_s", "time_sec", "seconds", "timestamp", "time_ms"}:
            deltas = np.diff(curve)
            if np.isfinite(deltas).all() and deltas.size and (deltas > 0).all():
                step = float(np.median(deltas))
                if np.allclose(deltas, step, rtol=0.05, atol=1e-9):
                    fs = _as_rate((1000 if key == "time_ms" else 1) / step)
        elif key in {"fs", "sampling_rate", "sampling_rate_hz"}:
            finite = curve[np.isfinite(curve)]
            if finite.size and np.allclose(finite, finite[0]):
                fs = _as_rate(finite[0])
        elif key not in {"index", "sample", "sample_index"} and np.isfinite(curve).sum() >= max(8, len(curve) // 2):
            channels[label] = curve
    # An explicitly named ECG lead goes first when it is present.
    channels = dict(sorted(channels.items(), key=lambda item: not item[0].casefold().startswith("ecg")))
    if not channels:
        raise ValueError("The CSV needs at least one numeric ECG column.")
    return UploadedECG(channels, fs)


def _read_mat(payload: bytes) -> UploadedECG:
    contents = loadmat(io.BytesIO(payload), simplify_cells=True)
    fields = {name.casefold(): value for name, value in contents.items() if not name.startswith("__")}
    if "ecg" not in fields:
        raise ValueError("The MAT file needs a top-level numeric variable named ecg.")
    waveform = np.asarray(fields["ecg"]).squeeze()
    if np.iscomplexobj(waveform) or not np.issubdtype(waveform.dtype, np.number):
        raise ValueError("The MAT variable ecg needs real numbers.")
    if waveform.ndim == 1:
        waveform = waveform[:, None]
    elif waveform.ndim == 2 and waveform.shape[0] <= 12 < waveform.shape[1]:
        waveform = waveform.T
    if waveform.ndim != 2 or waveform.shape[0] < 8 or not 1 <= waveform.shape[1] <= 12:
        raise ValueError("The MAT variable ecg needs a vector or a samples-by-leads matrix (up to 12 leads).")
    rate = next((fields[name] for name in ("fs", "sampling_rate", "sampling_rate_hz") if name in fields), None)
    return UploadedECG(
        {f"Lead {column + 1}": waveform[:, column].astype(float) for column in range(waveform.shape[1])},
        _as_rate(rate),
    )


def read_upload(payload: bytes, suffix: str) -> UploadedECG:
    """Read CSV or classic MATLAB files without altering recording units or time."""
    if not payload:
        raise ValueError("The selected file is empty.")
    if suffix.casefold() == ".csv":
        return _read_csv(payload)
    if suffix.casefold() == ".mat":
        try:
            return _read_mat(payload)
        except (NotImplementedError, OSError, MatReadError) as error:
            raise ValueError("Save this ECG as a CSV or a classic MATLAB MAT file containing ecg and fs.") from error
    raise ValueError("Choose a CSV or MATLAB MAT file.")


def finite_ranges(trace: np.ndarray):
    edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(trace), False]))
    return zip(edges[::2], edges[1::2], strict=True)


def _resample_ecg(raw: np.ndarray, source_fs: float, target_fs: float) -> np.ndarray:
    if source_fs == target_fs:
        return raw
    ratio = Fraction(target_fs / source_fs).limit_denominator(10_000)
    if np.isfinite(raw).all():
        return resample_poly(raw, ratio.numerator, ratio.denominator, padtype="line")
    # Resample each continuous span without spreading an acquisition gap.
    resampled = np.full(math.ceil(len(raw) * ratio), np.nan)
    for start, stop in finite_ranges(raw):
        if stop - start >= 2:
            first, last = round(start * ratio), round(stop * ratio)
            segment = resample_poly(raw[start:stop], ratio.numerator, ratio.denominator, padtype="line")
            size = min(last - first, len(segment))
            resampled[first:first + size] = segment[:size]
    return resampled


def analyze_ecg(raw: np.ndarray, fs: float, notch_hz: float | None, bundle: dict | None) -> Analysis:
    """Apply the training preprocessing contract and pool probabilities over full windows."""
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 1 or len(raw) < 2:
        raise ValueError("The selected ECG lead needs a one-dimensional sample sequence.")
    if _as_rate(fs) is None or len(raw) / fs < 2.0:
        raise ValueError("Analyse at least 2 seconds of ECG sampled above 80 Hz.")
    if not np.isfinite(raw).any():
        raise ValueError("The selected ECG lead has no finite values.")
    input_rate = fs
    target_rate = bundle.get("analysis_sampling_rate_hz") if bundle else None
    fs = float(target_rate) if target_rate else input_rate
    filtered = preprocess_trace(_resample_ecg(raw, input_rate, fs), fs, notch_hz)
    if not np.isfinite(filtered).any():
        raise ValueError("The lead has no continuous valid section long enough to filter.")

    peak_pieces, time_pieces, rr_pieces = [], [], []
    for start, stop in finite_ranges(filtered):
        local_peaks = detect_r_peaks(filtered[start:stop], fs)
        if len(local_peaks):
            peak_pieces.append(local_peaks + start)
        if len(local_peaks) >= 2:
            end_time, rr_ms = nn_intervals(local_peaks, fs)
            # Separator keeps Poincaré pairs and RR trend lines from crossing data gaps.
            time_pieces.extend((end_time + start / fs, np.array([np.nan])))
            rr_pieces.extend((rr_ms, np.array([np.nan])))
    peaks = np.concatenate(peak_pieces) if peak_pieces else np.empty(0, dtype=int)
    rr_time = np.concatenate(time_pieces)[:-1] if time_pieces else np.empty(0)
    rr_ms = np.concatenate(rr_pieces)[:-1] if rr_pieces else np.empty(0)

    duration = float(bundle["window_seconds"]) if bundle else 30.0
    overlap = float(bundle.get("overlap", bundle.get("overlap_fraction", 0.5))) if bundle else 0.5
    feature_rows = []
    feature_start, feature_seconds, display_features = None, None, {}
    windows_total = 0
    for start, stop in window_bounds(len(filtered), fs, duration, overlap):
        windows_total += 1
        window = filtered[start:stop]
        if not np.isfinite(window).all():
            continue
        row = extract_features(window, fs)
        if not np.isfinite(row.get("mean_rr_ms", np.nan)):
            continue
        if feature_start is None:
            display_features, feature_start, feature_seconds = row, start / fs, (stop - start) / fs
        feature_rows.append(row)

    if feature_start is None and len(peaks):
        start, stop = max(finite_ranges(filtered), key=lambda bounds: bounds[1] - bounds[0])
        stop = min(stop, start + round(duration * fs))
        if stop - start >= fs * 2:
            display_features = extract_features(filtered[start:stop], fs)
            feature_start, feature_seconds = start / fs, (stop - start) / fs

    probabilities = {}
    if bundle and feature_rows:
        columns = bundle["feature_columns"]
        matrix = pd.DataFrame.from_records(feature_rows).reindex(columns=columns)
        average = np.asarray(bundle["model"].predict_proba(matrix), dtype=float).mean(axis=0)
        classes = [str(label) for label in bundle["classes"]]
        if len(classes) != len(average) or not np.isfinite(average).all():
            raise ValueError("The installed classifier returned an invalid probability vector.")
        probabilities = dict(zip(classes, average, strict=True))
    return Analysis(
        raw, input_rate, filtered, fs, peaks, rr_time, rr_ms, display_features, feature_start, feature_seconds,
        probabilities, len(feature_rows), windows_total,
    )


def format_feature(features: dict[str, float], key: str, digits: int = 1) -> str:
    value = features.get(key, np.nan)
    if not np.isfinite(value):
        return "Unavailable"
    return f"{value:.{digits}f} {HRV_STATS[key][1]}"


def _chart_axis(axis):
    axis.grid(color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color(GRID)
    axis.tick_params(colors=MUTED)
    axis.xaxis.label.set_color(INK)
    axis.yaxis.label.set_color(INK)


def signal_figure(result: Analysis, start_seconds: float, length_seconds: float) -> Figure:
    figure = Figure(figsize=(9.2, 4.0), layout="constrained", facecolor="white")
    raw_axis, ecg_axis = figure.subplots(2, 1, sharex=True)
    start = round(start_seconds * result.fs)
    stop = min(len(result.filtered), start + round(length_seconds * result.fs))
    frame = np.arange(start, stop)
    # Draw local intervals at native resolution. The UI caps the displayed duration.
    time = frame / result.fs
    raw_start = round(start_seconds * result.raw_fs)
    raw_stop = min(len(result.raw), raw_start + round(length_seconds * result.raw_fs))
    raw_frame = np.arange(raw_start, raw_stop)
    raw_axis.plot(raw_frame / result.raw_fs, result.raw[raw_frame], color=MUTED, linewidth=0.8)
    ecg_axis.plot(time, result.filtered[frame], color=TEAL, linewidth=1.0)
    visible_peaks = result.peaks[(result.peaks >= start) & (result.peaks < stop)]
    if visible_peaks.size:
        ecg_axis.scatter(visible_peaks / result.fs, result.filtered[visible_peaks],
                         s=20, color=ORANGE, zorder=3, label="Detected R-peaks")
        ecg_axis.legend(frameon=False, loc="upper right", fontsize=8)
    for axis, label in ((raw_axis, "Raw ECG"), (ecg_axis, "Filtered ECG")):
        axis.set_title(label, loc="left", color=INK, fontsize=11, fontweight="bold")
        axis.set_ylabel("Amplitude (mV)")
        _chart_axis(axis)
    ecg_axis.set_xlabel("Time (s)")
    return figure


def hrv_figure(result: Analysis) -> Figure:
    figure = Figure(figsize=(9.2, 3.2), layout="constrained", facecolor="white")
    trend, poincare = figure.subplots(1, 2)
    trend.set_title("Beat intervals", loc="left", color=INK, fontsize=11, fontweight="bold")
    poincare.set_title("Poincaré plot", loc="left", color=INK, fontsize=11, fontweight="bold")
    trend.plot(result.rr_time, result.rr_ms, "o-", color=TEAL, markersize=2.5, linewidth=0.8)
    trend.set(xlabel="Time (s)", ylabel="NN interval (ms)")
    poincare.set(xlabel="NN[i] (ms)", ylabel="NN[i + 1] (ms)")
    x, y = result.rr_ms[:-1], result.rr_ms[1:]
    pairs = np.isfinite(x) & np.isfinite(y)
    if pairs.any():
        poincare.scatter(x[pairs], y[pairs], s=15, alpha=0.6, color=TEAL, edgecolor="none")
        low, high = np.min([x[pairs], y[pairs]]), np.max([x[pairs], y[pairs]])
        pad = max(10, 0.06 * (high - low))
        poincare.plot([low - pad, high + pad], [low - pad, high + pad], "--", color=MUTED, linewidth=0.8)
        poincare.set_xlim(low - pad, high + pad)
        poincare.set_ylim(low - pad, high + pad)
        poincare.set_aspect("equal", adjustable="box")
    else:
        poincare.text(0.5, 0.5, "Insufficient successive intervals", transform=poincare.transAxes,
                      ha="center", va="center", color=MUTED, fontsize=9)
    for axis in (trend, poincare):
        _chart_axis(axis)
    return figure


def quadrant_figure(probabilities: dict[str, float]) -> Figure:
    figure = Figure(figsize=(5.1, 4.1), layout="constrained", facecolor="white")
    axis = figure.subplots()
    winner = max(probabilities, key=probabilities.get) if probabilities else None
    for key, (_, x, y) in QUADRANTS.items():
        selected = key == winner
        axis.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1,
                                 color="#d4efea" if selected else "#f1f6f7"))
        axis.text(x, y + 0.10, key, ha="center", weight="bold", fontsize=12, color=INK)
        if key in probabilities:
            axis.text(x, y - 0.15, f"{probabilities[key]:.1%}", ha="center", fontsize=10,
                      color=TEAL if selected else MUTED)
    axis.axhline(0, color="white", linewidth=2)
    axis.axvline(0, color="white", linewidth=2)
    axis.set(xlim=(-1, 1), ylim=(-1, 1), xticks=[-0.5, 0.5], yticks=[-0.5, 0.5],
             xticklabels=["Low", "High"], yticklabels=["Low", "High"], xlabel="Valence", ylabel="Arousal")
    axis.tick_params(colors=MUTED, length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    return figure


def figure_bytes(figure: Figure, dpi: int = 150) -> bytes:
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=dpi)
    return output.getvalue()


def make_pdf(result: Analysis, source: str, model_name: str, notes: str = "") -> bytes:
    """Build a standalone PDF from the completed analysis in memory."""
    from pathlib import Path
    from xml.sax.saxutils import escape

    from matplotlib import get_data_path
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    if "ECG Sans" not in pdfmetrics.getRegisteredFontNames():
        fonts = Path(get_data_path()) / "fonts" / "ttf"
        pdfmetrics.registerFont(TTFont("ECG Sans", str(fonts / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("ECG Sans Bold", str(fonts / "DejaVuSans-Bold.ttf")))
        pdfmetrics.registerFontFamily("ECG Sans", normal="ECG Sans", bold="ECG Sans Bold")
    output = io.BytesIO()
    page = SimpleDocTemplate(output, pagesize=A4, topMargin=30, bottomMargin=30,
                             leftMargin=36, rightMargin=36, title="ECG emotion recognition report")
    title = ParagraphStyle("Title", fontName="ECG Sans Bold", fontSize=20, leading=25, textColor=colors.HexColor(INK))
    heading = ParagraphStyle("Heading", fontName="ECG Sans Bold", fontSize=10.5, leading=14,
                             textColor=colors.HexColor(TEAL), spaceBefore=8, spaceAfter=4)
    body = ParagraphStyle("Body", fontName="ECG Sans", fontSize=8.5, leading=12, textColor=colors.HexColor(INK))
    rate_text = f"{result.raw_fs:g} Hz input"
    if result.fs != result.raw_fs:
        rate_text += f" / {result.fs:g} Hz analysis"
    content = [Paragraph("ECG emotion recognition", title), Spacer(1, 5),
               Paragraph(f"{escape(source)} / {rate_text} / {result.duration:.1f} s / {len(result.peaks)} peaks", body),
               Paragraph("Prediction", heading)]
    if result.quadrant:
        label = QUADRANTS[result.quadrant][0]
        top = result.probabilities[result.quadrant]
        content.extend([
            Paragraph(f"<b>{result.quadrant}</b> / {label} / {top:.1%} mean model probability", body),
            Paragraph(f"{escape(model_name)} / {result.windows_used} usable windows. Probabilities are uncalibrated.", body),
            Paragraph(" / ".join(f"{key} {value:.1%}" for key, value in result.probabilities.items()), body),
        ])
    else:
        content.append(Paragraph("Prediction unavailable for this analysis.", body))
    content.append(Paragraph("Heart rate variability", heading))
    if result.feature_start is not None:
        content.append(Paragraph(f"First usable feature segment, starting at {result.feature_start:.1f} s "
                                 f"and lasting {result.feature_seconds:.1f} s.", body))
    rows = [[label, format_feature(result.features, key)] for key, (label, _) in HRV_STATS.items()]
    stats = Table(rows, colWidths=[182, 115], hAlign="LEFT")
    stats.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), "ECG Sans"),
                              ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                              ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)),
                              ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor(GRID)),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    if result.probabilities:
        quadrant = quadrant_figure(result.probabilities)
        map_width = 150
        diagram = Image(io.BytesIO(figure_bytes(quadrant, 165)), width=map_width,
                        height=map_width * quadrant.get_figheight() / quadrant.get_figwidth())
        summary = Table([[stats, diagram]], colWidths=[306, 180], hAlign="LEFT")
        summary.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                     ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        content.append(summary)
    else:
        content.append(stats)
    content.append(Paragraph("Signal and beat intervals", heading))
    start = result.feature_start or 0.0
    signal = signal_figure(result, start, min(8.0, result.duration - start))
    hrv = hrv_figure(result)
    chart_width = page.width - 64
    for figure in (signal, hrv):
        ratio = figure.get_figheight() / figure.get_figwidth()
        content.append(Image(io.BytesIO(figure_bytes(figure, 115)), width=chart_width, height=ratio * chart_width))
    content.append(Paragraph("Research use. Predictions estimate a video-elicited self-report category "
                             "from ECG. A new recording may differ from the training conditions.", body))
    if notes:
        content.append(Paragraph(escape(notes), body))
    page.build(content)
    return output.getvalue()
