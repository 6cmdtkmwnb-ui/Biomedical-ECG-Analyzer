import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

record = wfdb.rdrecord("data/100")

fs = record.fs
duration = 5

signal = record.p_signal[:duration * fs, 0]

time = np.arange(len(signal)) / fs

sos = butter(4, [0.5, 40], btype="bandpass",
             fs=fs, output="sos")

filtered_signal = sosfiltfilt(sos, signal)

plt.subplot(2, 1, 1)
plt.plot(time, signal)
plt.title("Original ECG")
plt.grid()

plt.subplot(2, 1, 2)
plt.plot(time, filtered_signal)
plt.title("Filtered ECG")
plt.xlabel("Time (seconds)")
plt.grid()

plt.tight_layout()
from scipy.signal import find_peaks

peaks, properties = find_peaks(
    filtered_signal,
    height=0.5,
    distance=0.3 * fs
)

plt.plot(time[peaks],
         filtered_signal[peaks],
         "ro")

print("Number of peaks:", len(peaks))
import numpy as np

rr_intervals = np.diff(peaks) / fs

mean_rr = np.mean(rr_intervals)

heart_rate = 60 / mean_rr

print("RR intervals:", rr_intervals)
print("Mean RR:", mean_rr)
print("Heart Rate:", heart_rate, "BPM")
import numpy as np

rr_intervals = np.diff(peaks) / fs

mean_rr = np.mean(rr_intervals)

heart_rate = 60 / mean_rr

print("RR intervals:", rr_intervals)
print("Mean RR:", mean_rr)
print("Heart Rate:", heart_rate, "BPM")
sdnn = np.std(rr_intervals, ddof=1) * 1000

rmssd = np.sqrt(
    np.mean(np.diff(rr_intervals)**2)
) * 1000

print("SDNN:", sdnn, "ms")
print("RMSSD:", rmssd, "ms")
annotation = wfdb.rdann("data/100", "atr")

print("Annotation samples:")
print(annotation.sample[:10])

print("Annotation symbols:")
print(annotation.symbol[:10])
reference_peaks = np.array([
    sample
    for sample, symbol in zip(
        annotation.sample, annotation.symbol
    )
    if sample < len(filtered_signal)
    and symbol in ["N", "A"]
])

print("Reference peaks:", reference_peaks)
print("Detected peaks:", peaks)
print("Reference count:", len(reference_peaks))
tolerance = int(0.05 * record.fs)

tp = 0
matched = set()

for peak in peaks:
    distances = np.abs(reference_peaks - peak)

    for idx in np.argsort(distances):
        if distances[idx] > tolerance:
            break

        if idx not in matched:
            tp += 1
            matched.add(idx)
            break

fp = len(peaks) - tp
fn = len(reference_peaks) - tp

print("True Positives:", tp)
print("False Positives:", fp)
print("False Negatives:", fn)
sensitivity = tp / (tp + fn) if tp + fn else 0
precision = tp / (tp + fp) if tp + fp else 0

f1 = (
    2 * precision * sensitivity /
    (precision + sensitivity)
    if precision + sensitivity else 0
)

print("Sensitivity:", sensitivity * 100, "%")
print("Precision:", precision * 100, "%")
print("F1 Score:", f1 * 100, "%")
# ECG Analysis Dashboard

fig, ax = plt.subplots(2, 3, figsize=(16, 9))

fig.suptitle("ECG Analysis Dashboard",
             fontsize=22, fontweight="bold")

# 1. Original ECG
ax[0, 0].plot(time, signal, color="steelblue")
ax[0, 0].set_title("Original ECG")
ax[0, 0].set_xlim(0, 5)
ax[0, 0].set_xlabel("Time (s)")
ax[0, 0].set_ylabel("Amplitude (mV)")
ax[0, 0].grid(alpha=0.3)

# 2. Filtered ECG + R-peaks
ax[0, 1].plot(time, filtered_signal)
ax[0, 1].plot(time[peaks],
              filtered_signal[peaks], "ro")
ax[0, 1].set_title("R-Peak Detection")
ax[0, 1].set_xlim(0, 5)
ax[0, 1].grid(alpha=0.3)

# 3. Heart Rate
ax[0, 2].axis("off")

ax[0, 2].text(
    0.5, 0.7, "Heart Rate",
    ha="center", fontsize=18
)

ax[0, 2].text(
    0.5, 0.4, f"{heart_rate:.2f} BPM",
    ha="center", fontsize=30,
    color="green", fontweight="bold"
)

# 4. RR Intervals
ax[1, 0].plot(
    rr_intervals * 1000,
    marker="o", color="purple"
)

ax[1, 0].set_title("RR Intervals")
ax[1, 0].set_xlabel("Interval Index")
ax[1, 0].set_ylabel("Milliseconds")
ax[1, 0].grid(alpha=0.3)

# 5. Algorithm Performance
metrics = ["Sensitivity", "Precision", "F1"]

values = [
    sensitivity * 100,
    precision * 100,
    f1 * 100
]

bars = ax[1, 1].bar(
    metrics, values,
    color=["steelblue", "green", "purple"]
)

ax[1, 1].bar_label(bars, fmt="%.1f%%")
ax[1, 1].set_ylim(0, 115)
ax[1, 1].set_title("Algorithm Performance")

# 6. HRV Results
bars = ax[1, 2].bar(
    ["SDNN", "RMSSD"],
    [sdnn, rmssd],
    color=["orange", "teal"]
)

ax[1, 2].bar_label(bars, fmt="%.2f")
ax[1, 2].set_title("HRV Analysis")
ax[1, 2].set_ylabel("Milliseconds")
ax[1, 2].margins(y=0.2)

plt.tight_layout()

plt.savefig("ECG_Dashboard.png", dpi=300)
# ECG Analysis Dashboard

fig, ax = plt.subplots(2, 3, figsize=(16, 9))

fig.suptitle("ECG Analysis Dashboard",
             fontsize=22, fontweight="bold")

# 1. Original ECG
ax[0, 0].plot(time, signal, color="steelblue")
ax[0, 0].set_title("Original ECG")
ax[0, 0].set_xlim(0, 5)
ax[0, 0].set_xlabel("Time (s)")
ax[0, 0].set_ylabel("Amplitude (mV)")
ax[0, 0].grid(alpha=0.3)

# 2. Filtered ECG + R-peaks
ax[0, 1].plot(time, filtered_signal)
ax[0, 1].plot(time[peaks],
              filtered_signal[peaks], "ro")
ax[0, 1].set_title("R-Peak Detection")
ax[0, 1].set_xlim(0, 5)
ax[0, 1].grid(alpha=0.3)

# 3. Heart Rate
ax[0, 2].axis("off")

ax[0, 2].text(
    0.5, 0.7, "Heart Rate",
    ha="center", fontsize=18
)

ax[0, 2].text(
    0.5, 0.4, f"{heart_rate:.2f} BPM",
    ha="center", fontsize=30,
    color="green", fontweight="bold"
)

# 4. RR Intervals
ax[1, 0].plot(
    rr_intervals * 1000,
    marker="o", color="purple"
)

ax[1, 0].set_title("RR Intervals")
ax[1, 0].set_xlabel("Interval Index")
ax[1, 0].set_ylabel("Milliseconds")
ax[1, 0].grid(alpha=0.3)

# 5. Algorithm Performance
metrics = ["Sensitivity", "Precision", "F1"]

values = [
    sensitivity * 100,
    precision * 100,
    f1 * 100
]

bars = ax[1, 1].bar(
    metrics, values,
    color=["steelblue", "green", "purple"]
)

ax[1, 1].bar_label(bars, fmt="%.1f%%")
ax[1, 1].set_ylim(0, 115)
ax[1, 1].set_title("Algorithm Performance")

# 6. HRV Results
bars = ax[1, 2].bar(
    ["SDNN", "RMSSD"],
    [sdnn, rmssd],
    color=["orange", "teal"]
)

ax[1, 2].bar_label(bars, fmt="%.2f")
ax[1, 2].set_title("HRV Analysis")
ax[1, 2].set_ylabel("Milliseconds")
ax[1, 2].margins(y=0.2)

plt.tight_layout()

plt.savefig("ECG_Dashboard.png", dpi=300)


plt.show()
