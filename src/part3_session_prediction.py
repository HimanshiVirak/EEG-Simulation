from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import welch, coherence
from simulator import simulate

FS = 250
WINDOW = 1000
DURATION = 300
N_SIMULATIONS = 100

DATA_DIR = Path("data/processed")
OUT_DIR = Path("outputs/part3")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "alpha_peak_hz",
    "alpha_power_uv2",
    "one_over_f_exponent",
    "alpha_coherence"
]


def extract_session_features(eeg):
    """Extract median features from 4-second Fp1/Fp2 windows."""
    results = {name: [] for name in FEATURES}

    for window in eeg:
        channel_peaks = []
        channel_powers = []
        channel_exponents = []

        for ch in range(2):
            freqs, psd = welch(
                window[ch], fs=FS, nperseg=WINDOW
            )

            alpha = (freqs >= 8) & (freqs <= 13)
            alpha_freqs = freqs[alpha]
            alpha_psd = psd[alpha]

            channel_peaks.append(
                alpha_freqs[np.argmax(alpha_psd)]
            )
            channel_powers.append(
                np.trapezoid(alpha_psd, alpha_freqs)
            )

            fit_mask = (
                (freqs >= 2) &
                (freqs <= 40) &
                ~((freqs >= 8) & (freqs <= 13))
            )

            slope = np.polyfit(
                np.log10(freqs[fit_mask]),
                np.log10(psd[fit_mask] + 1e-20),
                1
            )[0]

            channel_exponents.append(-slope)

        cfreqs, coh = coherence(
            window[0],
            window[1],
            fs=FS,
            nperseg=500,
            noverlap=250
        )

        alpha_coh = (cfreqs >= 8) & (cfreqs <= 13)

        results["alpha_peak_hz"].append(
            np.mean(channel_peaks)
        )
        results["alpha_power_uv2"].append(
            np.mean(channel_powers)
        )
        results["one_over_f_exponent"].append(
            np.mean(channel_exponents)
        )
        results["alpha_coherence"].append(
            np.mean(coh[alpha_coh])
        )

    return {
        key: float(np.nanmedian(values))
        for key, values in results.items()
    }


def load_real_session(subject, session):
    path = DATA_DIR / (
        f"{subject}_session{session}_eyesclosed.npz"
    )
    data = np.load(path)
    return data["eeg"]


def fit_person_parameters(session1):
    """Fit person-level parameters using session 1 only."""
    features = extract_session_features(session1)

    return {
        "alpha_frequency_hz": features["alpha_peak_hz"],
        "alpha_power_uv2": max(features["alpha_power_uv2"], 0.1),
        "one_over_f_exponent": np.clip(
            features["one_over_f_exponent"], 0.7, 2.2
        ),
        "alpha_bandwidth_hz": 1.5
    }


def generate_future_session(
    subject, session, parameters, replicate, session_effects
):
    """Generate one calibrated 300-second future session."""
    eeg, truth, masks = simulate(
        person_id=subject,
        session_id=f"session{session}_rep{replicate:03d}",
        duration_s=DURATION,
        fs=FS,
        artifacts=True,
        seed=replicate,
        person_parameters=parameters,
        session_effects=session_effects
    )

    windows = eeg.reshape(2, -1, WINDOW).transpose(1, 0, 2)
    return extract_session_features(windows)


def load_calibration_effects():
    path = OUT_DIR / "calibration_session_changes.csv"
    df = pd.read_csv(path)

    effects = {}
    for session in (2, 3):
        subset = df[df["session"] == session].set_index("feature")

        effects[session] = {
            "alpha_frequency_change": (
                float(subset.loc["alpha_peak", "mean_change"]),
                float(subset.loc["alpha_peak", "sd_change"])
            ),
            "log_alpha_power_change": (
                float(subset.loc["log_alpha_power", "mean_change"]),
                float(subset.loc["log_alpha_power", "sd_change"])
            ),
            "exponent_change": (
                float(subset.loc["exponent", "mean_change"]),
                float(subset.loc["exponent", "sd_change"])
            )
        }

    return effects


def sample_session_effects(distributions, seed):
    rng = np.random.default_rng(seed)

    return {
        name: float(rng.normal(mean, sd))
        for name, (mean, sd) in distributions.items()
    }


def main():
    calibration_effects = load_calibration_effects()
    prediction_rows = []

    for subject_num in range(21, 31):
        subject = f"sub-{subject_num:02d}"
        print(f"\nProcessing {subject}", flush=True)

        # Only session 1 is used for fitting.
        session1 = load_real_session(subject, 1)
        parameters = fit_person_parameters(session1)

        print("Session-1 fitted parameters:", parameters)

        for future_session in (2, 3):
            observed_eeg = load_real_session(
                subject, future_session
            )
            observed = extract_session_features(observed_eeg)

            simulated = {feature: [] for feature in FEATURES}

            for rep in range(N_SIMULATIONS):
                effects = sample_session_effects(
                    calibration_effects[future_session],
                    seed=subject_num * 100000
                         + future_session * 1000 + rep
                )

                generated = generate_future_session(
                    subject,
                    future_session,
                    parameters,
                    rep,
                    effects
                )

                for feature in FEATURES:
                    simulated[feature].append(
                        generated[feature]
                    )

            for feature in FEATURES:
                values = np.asarray(simulated[feature])

                lower, upper = np.quantile(
                    values, [0.05, 0.95]
                )

                prediction_rows.append({
                    "subject": subject,
                    "session": future_session,
                    "feature": feature,
                    "observed": observed[feature],
                    "predicted_median": np.median(values),
                    "lower_90": lower,
                    "upper_90": upper,
                    "inside_90_interval": bool(
                        lower <= observed[feature] <= upper
                    )
                })

            print(
                f"Session {future_session}: "
                "prediction intervals calculated.",
                flush=True
            )

    results = pd.DataFrame(prediction_rows)

    results.to_csv(
        OUT_DIR / "prediction_intervals.csv",
        index=False
    )

    summary = (
        results.groupby(["session", "feature"])
        ["inside_90_interval"]
        .agg(["sum", "count", "mean"])
        .reset_index()
    )

    summary.to_csv(
        OUT_DIR / "coverage_summary.csv",
        index=False
    )

    print("\n90% PREDICTION INTERVAL COVERAGE")
    print(summary.to_string(index=False))

    print("\nSaved results in:", OUT_DIR)


if __name__ == "__main__":
    main()
