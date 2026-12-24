import subprocess
import sys

subjects = [f"sub-{i:02d}" for i in range(1, 31)]
sessions = ["session1", "session2", "session3"]

command = [
    "openneuro-py", "download",
    "--dataset", "ds004148",
    "--tag", "1.0.1",
    "--target_dir", "data/raw",
    "--max_concurrent_downloads", "3"
]

for subject in subjects:
    for session in sessions:
        prefix = f"{subject}_ses-{session}_task-eyesclosed_eeg"

        folder = f"{subject}/ses-{session}/eeg/"

        for extension in [".eeg", ".vhdr", ".vmrk"]:
            command.extend([
                "--include",
                folder + prefix + extension
            ])

print("Starting download of 90 eyes-closed recordings...")
print("This may take some time.")

result = subprocess.run(command)

if result.returncode == 0:
    print("\nDownload command completed.")
else:
    print("\nDownload failed. Return code:", result.returncode)
    sys.exit(result.returncode)
