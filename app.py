import streamlit as st
import wfdb
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
st.set_page_config(
    page_title="ECG Analyzer",
    layout="wide"
)

st.title("Biomedical ECG Analyzer")
st.subheader("Interactive ECG Signal Processing")

data_folder = Path("data")

records = sorted([
    file.stem for file in data_folder.glob("*.hea")
])

selected_record = st.sidebar.selectbox(
    "Select ECG Record", records
)

record_path = str(data_folder / selected_record)

record = wfdb.rdrecord(record_path)

fs = record.fs

st.sidebar.header("ECG Settings")

duration = st.sidebar.slider(
    "Duration (seconds)", 1, 60, 5
)

lead = st.sidebar.selectbox(
    "Select ECG Lead", record.sig_name
)

channel = record.sig_name.index(lead)

samples = int(duration * fs)

signal = record.p_signal[:samples, channel]

time = np.arange(len(signal)) / fs

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=time,
    y=signal,
    mode="lines",
    name=lead
))

fig.update_layout(
    title="Original ECG Signal",
    xaxis_title="Time (seconds)",
    yaxis_title="Amplitude (mV)",
    height=450
)

st.plotly_chart(fig)

from scipy.signal import butter, filtfilt, find_peaks
import numpy as np

ecg = record.p_signal[:samples, channel]
t = np.arange(len(ecg)) / fs

# Bandpass Filter
b, a = butter(4, [0.5, 40], btype="bandpass", fs=fs)
filtered_ecg = filtfilt(b, a, ecg)

# R-Peak Detection
peaks, _ = find_peaks(
    filtered_ecg,
    distance=int(0.3 * fs),
    prominence=0.5
)

st.subheader("Filtered ECG & R-Peak Detection")

import plotly.graph_objects as go

fig2 = go.Figure()

fig2.add_trace(go.Scatter(
    x=t,
    y=filtered_ecg,
    mode="lines",
    name="Filtered ECG"
))

fig2.add_trace(go.Scatter(
    x=t[peaks],
    y=filtered_ecg[peaks],
    mode="markers",
    name="R-Peaks",
    marker=dict(color="red", size=9)
))

fig2.update_layout(
    xaxis_title="Time (seconds)",
    yaxis_title="Amplitude (mV)",
    height=450
)

st.plotly_chart(fig2)
st.subheader("Heart Rate & RR Analysis")

if len(peaks) >= 2:

    rr_intervals = np.diff(peaks) / fs
    mean_rr = np.mean(rr_intervals)
    heart_rate = 60 / mean_rr

    col1, col2, col3 = st.columns(3)

    col1.metric("Heart Rate", f"{heart_rate:.2f} BPM")
    col2.metric("Detected Beats", len(peaks))
    col3.metric("Mean RR", f"{mean_rr * 1000:.2f} ms")

    fig3 = go.Figure()

    fig3.add_trace(go.Scatter(
        x=np.arange(1, len(rr_intervals) + 1),
        y=rr_intervals * 1000,
        mode="lines+markers",
        line=dict(color="purple")
    ))

    fig3.update_layout(
        title="RR Intervals",
        xaxis_title="Interval Number",
        yaxis_title="Milliseconds",
        height=350
    )

    st.plotly_chart(fig3)

else:
    st.warning("Not enough detected beats.")
    st.subheader("Heart Rate Variability (HRV)")

if len(peaks) >= 3:

    rr_ms = np.diff(peaks) / fs * 1000

    sdnn = np.std(rr_ms, ddof=1)

    rmssd = np.sqrt(
        np.mean(np.diff(rr_ms)**2)
    )

    col1, col2 = st.columns(2)

    col1.metric("SDNN Estimate", f"{sdnn:.2f} ms")
    col2.metric("RMSSD Estimate", f"{rmssd:.2f} ms")

    fig4 = go.Figure(go.Bar(
        x=["SDNN", "RMSSD"],
        y=[sdnn, rmssd],
        marker_color=["orange", "teal"],
        text=[f"{sdnn:.2f}", f"{rmssd:.2f}"],
        textposition="outside"
    ))

    fig4.update_layout(
        title="HRV Analysis",
        yaxis_title="Milliseconds",
        height=400
    )

    st.plotly_chart(fig4)

else:
    st.warning("Not enough beats for HRV analysis.")
    st.subheader("Algorithm Performance")

import wfdb

annotation = wfdb.rdann("data/100", "atr")

beat_symbols = {
    "N", "L", "R", "B", "A", "a", "J",
    "S", "V", "r", "F", "e", "j", "n",
    "E", "/", "f", "Q", "?"
}

reference_peaks = np.array([
    s for s, symbol in zip(
        annotation.sample, annotation.symbol
    )
    if s < len(ecg) and symbol in beat_symbols
], dtype=int)

tolerance = int(0.1 * fs)

matched = set()
tp = 0

for peak in peaks:

    candidates = [
        i for i, ref in enumerate(reference_peaks)
        if abs(peak - ref) <= tolerance
        and i not in matched
    ]

    if candidates:
        best = min(
            candidates,
            key=lambda i: abs(peak - reference_peaks[i])
        )
        matched.add(best)
        tp += 1

fp = len(peaks) - tp
fn = len(reference_peaks) - tp

sensitivity = tp / (tp + fn) if tp + fn else 0
precision = tp / (tp + fp) if tp + fp else 0

f1 = (
    2 * precision * sensitivity /
    (precision + sensitivity)
    if precision + sensitivity else 0
)

col1, col2, col3 = st.columns(3)

col1.metric("True Positives", tp)
col2.metric("False Positives", fp)
col3.metric("False Negatives", fn)

values = [
    sensitivity * 100,
    precision * 100,
    f1 * 100
]

fig5 = go.Figure(go.Bar(
    x=["Sensitivity", "Precision", "F1 Score"],
    y=values,
    marker_color=["blue", "green", "purple"],
    text=[f"{v:.2f}%" for v in values],
    textposition="outside"
))

fig5.update_layout(
    yaxis_title="Percentage (%)",
    yaxis_range=[0, 115],
    height=400
)

st.plotly_chart(fig5)

