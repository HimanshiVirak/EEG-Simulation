import glob
import os
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.fft import rfft, irfft, next_fast_len

FS = 250
MAX_LAG_SECONDS = 5
DECIMATION = 25
OUT_FS = FS / DECIMATION

def alpha_envelope(signal):
    sos = butter(
        4, [8, 13],
        btype="bandpass",
        fs=FS,
        output="sos"
    )
    filtered = sosfiltfilt(sos, signal)
    envelope = np.abs(hilbert(filtered))
    return envelope[::DECIMATION]

def autocorrelation(envelope):
    x = envelope - np.mean(envelope)
    n = len(x)

    fft_size = next_fast_len(2 * n - 1)
    spectrum = rfft(x, n=fft_size)
    corr = irfft(spectrum * np.conjugate(spectrum), n=fft_size)
    corr = corr[:int(MAX_LAG_SECONDS * OUT_FS) + 1]

    return corr / corr[0]

def process_files(files, dataset):
    results = []

    for i, filename in enumerate(files):
        data = np.load(filename)

        if dataset == "Real":
            windows = data["eeg"]
        else:
            eeg = data["eeg"]
            windows = eeg.reshape(2, -1, 1000).transpose(1, 0, 2)

        basename = os.path.basename(filename)
        print(f"Processing {dataset}: {basename} ({i+1}/{len(files)})")

        for channel_index, channel in enumerate(["Fp1", "Fp2"]):
            envelopes = [
                alpha_envelope(window[channel_index])
                for window in windows
            ]

            full_envelope = np.concatenate(envelopes)
            acf = autocorrelation(full_envelope)

            results.append({
                "Dataset": dataset,
                "File": basename,
                "Channel": channel,
                "ACF_0.5s": acf[int(0.5 * OUT_FS)],
                "ACF_1s": acf[int(1.0 * OUT_FS)],
                "ACF_2s": acf[int(2.0 * OUT_FS)],
                "ACF_5s": acf[int(5.0 * OUT_FS)]
            })

    return results

real_files = sorted(glob.glob("data/processed/sub-*_eyesclosed.npz"))
real_files = [
    f for f in real_files
    if int(os.path.basename(f).split("_")[0].split("-")[1]) <= 20
]

synthetic_files = sorted(
    glob.glob("data/processed/synthetic_calibration/*.npz")
)

results = []
results += process_files(real_files, "Real")
results += process_files(synthetic_files, "Synthetic")

df = pd.DataFrame(results)

summary = df.groupby(
    ["Dataset", "Channel"]
)[
    ["ACF_0.5s", "ACF_1s", "ACF_2s", "ACF_5s"]
].median()

os.makedirs("outputs/tables", exist_ok=True)

df.to_csv(
    "outputs/tables/alpha_envelope_autocorrelation.csv",
    index=False
)

summary.to_csv(
    "outputs/tables/alpha_envelope_autocorrelation_summary.csv"
)

print("\nALPHA ENVELOPE AUTOCORRELATION")
print(summary.round(3))

print("\nSaved autocorrelation tables.")
