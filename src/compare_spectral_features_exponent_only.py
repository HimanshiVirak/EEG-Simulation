import glob
import os
import re
import numpy as np
import pandas as pd
from scipy.signal import welch

FS = 250
N = 1000

real_files = sorted(glob.glob("data/processed/sub-*_eyesclosed.npz"))
real_files = [
    f for f in real_files
    if int(os.path.basename(f).split("_")[0].split("-")[1]) <= 20
]

synthetic_files = sorted(
    glob.glob("data/processed/synthetic_calibration_exponent_only/*.npz")
)

records = []

def extract_features(signal):
    freqs, psd = welch(signal, fs=FS, nperseg=N)

    alpha_mask = (freqs >= 8) & (freqs <= 13)
    alpha_freqs = freqs[alpha_mask]
    alpha_psd = psd[alpha_mask]

    peak = alpha_freqs[np.argmax(alpha_psd)]
    alpha_power = np.trapezoid(alpha_psd, alpha_freqs)

    slope_mask = (
        (freqs >= 2) & (freqs <= 40) &
        ~((freqs >= 8) & (freqs <= 13))
    )

    slope = np.polyfit(
        np.log10(freqs[slope_mask]),
        np.log10(psd[slope_mask]),
        1
    )[0]

    return peak, alpha_power, -slope


def get_ids(filename):
    basename = os.path.basename(filename)

    person_match = re.search(r"person_(\d+)", basename)
    if person_match:
        person_id = int(person_match.group(1))
    else:
        person_match = re.search(r"sub-(\d+)", basename)
        person_id = int(person_match.group(1))

    session_match = re.search(r"session[_-]?(\d+)", basename)
    if not session_match:
        raise ValueError(f"Could not identify session in {basename}")

    return person_id, int(session_match.group(1))


def process_file(filename, dataset):
    person_id, session_id = get_ids(filename)
    data = np.load(filename)

    if dataset == "Real":
        windows = data["eeg"]
    else:
        eeg = data["eeg"]
        windows = eeg.reshape(2, -1, N).transpose(1, 0, 2)

    for window_id, window in enumerate(windows):
        for ch, channel_name in enumerate(["Fp1", "Fp2"]):
            peak, power, exponent = extract_features(window[ch])

            records.append([
                dataset,
                person_id,
                session_id,
                window_id,
                channel_name,
                peak,
                power,
                exponent
            ])


for filename in real_files:
    process_file(filename, "Real")

for filename in synthetic_files:
    process_file(filename, "Synthetic")


df = pd.DataFrame(
    records,
    columns=[
        "Dataset",
        "Person_ID",
        "Session_ID",
        "Window_ID",
        "Channel",
        "Alpha_peak_Hz",
        "Alpha_power",
        "One_over_f_exponent"
    ]
)

summary = df.groupby(
    ["Dataset", "Channel"]
)[
    ["Alpha_peak_Hz", "Alpha_power", "One_over_f_exponent"]
].median()

os.makedirs("outputs/tables", exist_ok=True)

df.to_csv(
    "outputs/tables/spectral_features_comparison_exponent_only.csv",
    index=False
)

summary.to_csv(
    "outputs/tables/spectral_features_summary_exponent_only.csv"
)

print("\nMEDIAN SPECTRAL FEATURES")
print(summary.round(3))

print("\nRecords by dataset:")
print(df["Dataset"].value_counts())

print("\nUnique people by dataset:")
print(df.groupby("Dataset")["Person_ID"].nunique())

print("\nUnique sessions by dataset:")
print(df.groupby("Dataset")["Session_ID"].nunique())

print("\nSaved updated spectral feature tables.")
