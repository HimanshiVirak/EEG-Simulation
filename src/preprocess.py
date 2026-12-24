from pathlib import Path
import numpy as np
import pandas as pd
import mne

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
TABLE_DIR = Path("outputs/tables")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

ORIGINAL_FS = 500
TARGET_FS = 250
WINDOW_SECONDS = 4
WINDOW_SAMPLES = TARGET_FS * WINDOW_SECONDS

CHANNELS = ["Fp1", "Fp2"]
results = []

for subject_num in range(1, 31):
    subject = f"sub-{subject_num:02d}"

    for session_num in range(1, 4):
        session = f"session{session_num}"

        filename = (
            f"{subject}_ses-{session}_task-eyesclosed_eeg.vhdr"
        )
        vhdr_path = (
            RAW_DIR / subject / f"ses-{session}" / "eeg" / filename
        )

        print(f"Processing {subject}, {session}...")

        # Read original recording
        raw = mne.io.read_raw_brainvision(
            str(vhdr_path),
            preload=True,
            verbose="ERROR"
        )

        # Select only Fp1 and Fp2. Do not rereference.
        raw.pick_channels(CHANNELS)

        # Resample to 250 Hz
        raw.resample(TARGET_FS, verbose="ERROR")

        # Bandpass filter: 1–40 Hz
        raw.filter(
            l_freq=1.0,
            h_freq=40.0,
            verbose="ERROR"
        )

        # MNE stores EEG in volts; convert to microvolts.
        eeg_uv = raw.get_data() * 1e6

        # Divide into non-overlapping 4-second windows.
        n_windows = eeg_uv.shape[1] // WINDOW_SAMPLES

        windows = np.stack([
            eeg_uv[:, i * WINDOW_SAMPLES:(i + 1) * WINDOW_SAMPLES]
            for i in range(n_windows)
        ]).astype(np.float32)

        # Save each subject-session separately.
        output_path = (
            PROCESSED_DIR /
            f"{subject}_{session}_eyesclosed.npz"
        )

        np.savez_compressed(
            output_path,
            eeg=windows,
            channels=np.array(CHANNELS),
            fs=TARGET_FS,
            units="microvolts",
            window_seconds=WINDOW_SECONDS
        )

        results.append({
            "subject": subject,
            "session": session,
            "sampling_frequency": TARGET_FS,
            "channels": 2,
            "windows": n_windows,
            "samples_per_window": WINDOW_SAMPLES,
            "shape": str(windows.shape),
            "output_file": str(output_path)
        })

        print(f"  Saved {windows.shape}")

df = pd.DataFrame(results)
df.to_csv(TABLE_DIR / "preprocessing_summary.csv", index=False)

print("\nPreprocessing complete.")
print("Recordings:", len(df))
print("Total windows:", df["windows"].sum())
print("Expected windows: 6750")
print("Summary saved to outputs/tables/preprocessing_summary.csv")
