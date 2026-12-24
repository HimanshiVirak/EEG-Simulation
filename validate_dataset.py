from pathlib import Path
import mne
import pandas as pd

root = Path("data/raw")
results = []

for subject_num in range(1, 31):
    subject = f"sub-{subject_num:02d}"

    for session_num in range(1, 4):
        session = f"session{session_num}"
        stem = f"{subject}_ses-{session}_task-eyesclosed_eeg"
        folder = root / subject / f"ses-{session}" / "eeg"

        files = {
            ext: folder / f"{stem}.{ext}"
            for ext in ["eeg", "vhdr", "vmrk"]
        }

        missing = [ext for ext, path in files.items() if not path.is_file()]

        if missing:
            results.append({
                "subject": subject,
                "session": session,
                "status": "MISSING: " + ", ".join(missing)
            })
            continue

        try:
            raw = mne.io.read_raw_brainvision(
                str(files["vhdr"]),
                preload=False,
                verbose="ERROR"
            )

            results.append({
                "subject": subject,
                "session": session,
                "status": "OK",
                "sampling_frequency": raw.info["sfreq"],
                "channels": len(raw.ch_names),
                "duration_seconds": round(
                    raw.n_times / raw.info["sfreq"], 2
                ),
                "Fp1_present": "Fp1" in raw.ch_names,
                "Fp2_present": "Fp2" in raw.ch_names
            })

        except Exception as e:
            results.append({
                "subject": subject,
                "session": session,
                "status": "READ ERROR: " + str(e)
            })

df = pd.DataFrame(results)
df.to_csv("outputs/tables/dataset_validation.csv", index=False)

print("\nValidation summary:")
print(df["status"].value_counts().to_string())
print("\nTotal recordings checked:", len(df))
print("\nProblematic recordings:")
print(df[df["status"] != "OK"].to_string(index=False))
print("\nReport saved to outputs/tables/dataset_validation.csv")
