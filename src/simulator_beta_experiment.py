import hashlib
import numpy as np
from scipy.signal import butter, sosfiltfilt


def stable_seed(*values):
    """Create a reproducible seed from identifiers."""
    text = "_".join(map(str, values))
    digest = hashlib.sha256(text.encode()).digest()
    return int.from_bytes(digest[:4], "little")


def colored_noise(rng, n_samples, fs, exponent, scale):
    """Generate approximately 1/f^exponent noise."""
    freqs = np.fft.rfftfreq(n_samples, 1 / fs)

    amplitude = np.zeros_like(freqs)
    valid = freqs > 0

    amplitude[valid] = freqs[valid] ** (-exponent / 2)

    real = rng.normal(size=len(freqs))
    imag = rng.normal(size=len(freqs))

    spectrum = (real + 1j * imag) * amplitude
    spectrum[0] = 0

    noise = np.fft.irfft(spectrum, n=n_samples)
    noise = noise / (np.std(noise) + 1e-12)

    return noise * scale


def simulate(
    person_id,
    session_id,
    duration_s,
    fs=250,
    artifacts=True,
    seed=0
):
    """
    Simulate two-channel resting EEG.

    Returns
    -------
    eeg : ndarray, shape (2, n_samples), in microvolts
    truth : dict
        Parameters used to generate the recording.
    masks : dict
        Boolean masks identifying artifact samples.
    """

    rng = np.random.default_rng(
        stable_seed(person_id, session_id, seed)
    )

    n = int(duration_s * fs)
    time = np.arange(n) / fs

    # ---------------------------------
    # 1. Person-level parameters
    # ---------------------------------
    person_rng = np.random.default_rng(
        stable_seed(person_id, "person")
    )

    alpha_frequency = np.clip(
        person_rng.normal(9.75, 0.8), 8.0, 12.5
    )

    alpha_power = np.exp(
        person_rng.normal(np.log(7.2), 0.45)
    )

    exponent = np.clip(
        person_rng.normal(1.44, 0.25), 1.15, 2.2
    )

    alpha_bandwidth = np.clip(
        person_rng.normal(1.5, 0.4), 0.6, 3.0
    )

    # ---------------------------------
    # 2. Session-level variation
    # ---------------------------------
    session_rng = np.random.default_rng(
        stable_seed(person_id, session_id, "session")
    )

    session_alpha_shift = session_rng.normal(0, 0.25)
    session_power_scale = np.exp(
        session_rng.normal(0, 0.12)
    )
    session_noise_scale = np.exp(
        session_rng.normal(0, 0.10)
    )

    alpha_frequency_session = np.clip(
        alpha_frequency + session_alpha_shift,
        7.5, 13.0
    )

    alpha_power_session = alpha_power * session_power_scale

    # Convert integrated alpha power to approximate
    # sinusoidal amplitude: power = amplitude^2 / 2.
    alpha_amplitude = np.sqrt(2 * alpha_power_session)

    # ---------------------------------
    # 3. Shared alpha with waxing/waning
    # ---------------------------------
    envelope_noise = rng.normal(size=n)

    sos = butter(
        2, 0.15, fs=fs, output="sos"
    )

    envelope = sosfiltfilt(sos, envelope_noise)

    envelope = envelope / (np.std(envelope) + 1e-12)
    envelope = np.clip(1 + 0.25 * envelope, 0.1, 2.0)

    phase = rng.uniform(0, 2 * np.pi)

    # Generate alpha rhythm with controllable bandwidth
    lower_alpha = max(7.0, alpha_frequency_session - alpha_bandwidth / 2)
    upper_alpha = min(14.0, alpha_frequency_session + alpha_bandwidth / 2)

    alpha_noise = rng.normal(size=n)
    alpha_sos = butter(4, [lower_alpha, upper_alpha],
                       btype="bandpass", fs=fs, output="sos")
    alpha_component = sosfiltfilt(alpha_sos, alpha_noise)

    alpha_component /= np.std(alpha_component) + 1e-12
    alpha_component *= envelope
    alpha_component /= np.sqrt(np.mean(alpha_component ** 2)) + 1e-12

    shared_alpha = alpha_amplitude / np.sqrt(2) * alpha_component

    # ---------------------------------
    # 4. Experimental beta dynamics
    # ---------------------------------
    beta_power_person = np.exp(
        person_rng.normal(np.log(6.5), 0.20)
    )

    beta_power_session = beta_power_person * np.exp(
        session_rng.normal(0, 0.08)
    )

    beta_envelope_noise = rng.normal(size=n)
    beta_envelope_sos = butter(
        2, 0.12, fs=fs, output="sos"
    )
    beta_envelope = sosfiltfilt(
        beta_envelope_sos, beta_envelope_noise
    )
    beta_envelope /= np.std(beta_envelope) + 1e-12
    beta_envelope = np.clip(
        1 + 0.20 * beta_envelope, 0.2, 1.8
    )

    beta_sos = butter(
        4, [15, 25], btype="bandpass",
        fs=fs, output="sos"
    )
    beta_component = sosfiltfilt(
        beta_sos, rng.normal(size=n)
    )
    beta_component /= np.std(beta_component) + 1e-12
    beta_component *= beta_envelope
    beta_component /= np.sqrt(
        np.mean(beta_component ** 2)
    ) + 1e-12

    shared_beta = (
        np.sqrt(2 * beta_power_session) * beta_component
    )

    # ---------------------------------
    # 5. Generate two correlated channels
    # ---------------------------------
    eeg = np.zeros((2, n), dtype=np.float64)

    channel_gains = [
        session_rng.normal(1.0, 0.08),
        session_rng.normal(1.0, 0.08)
    ]

    # Preserve total background variance while controlling correlation
    shared_fraction = 0.80
    total_background_scale = np.sqrt(18.73**2 + 15.30**2)

    shared_background = colored_noise(
        rng, n, fs, exponent,
        scale=total_background_scale * session_noise_scale
    )

    independent_backgrounds = [
        colored_noise(
            rng, n, fs, exponent,
            scale=total_background_scale * session_noise_scale
        )
        for _ in range(2)
    ]

    for ch in range(2):

        coupled_background = (
            np.sqrt(shared_fraction) * shared_background
            + np.sqrt(1 - shared_fraction) * independent_backgrounds[ch]
        )

        channel_alpha = (
            shared_alpha * (0.85 if ch == 0 else 0.95)
            + rng.normal(0, 0.25, n)
        )

        channel_beta = (
            shared_beta * (0.85 if ch == 0 else 0.95)
            + rng.normal(0, 0.15, n)
        )

        signal = coupled_background + channel_alpha + channel_beta

        eeg[ch] = signal * channel_gains[ch]

    # 5. Artifact generation
    # ---------------------------------
    masks = {
        "eye_movement": np.zeros(n, dtype=bool),
        "muscle": np.zeros(n, dtype=bool),
        "electrode_drift": np.zeros(n, dtype=bool)
    }

    if artifacts:

        # Eye movement: slow transient affecting both channels
        n_eye = rng.integers(1, 4)

        for _ in range(n_eye):
            centre = rng.integers(0, n)
            width = rng.integers(int(0.15 * fs), int(0.5 * fs))
            start = max(0, centre - width // 2)
            end = min(n, centre + width // 2)

            local_time = np.arange(end - start) / fs
            pulse = np.exp(-local_time / 0.12)

            amplitude = rng.choice([-1, 1]) * rng.uniform(40, 100)

            eeg[0, start:end] += amplitude * pulse
            eeg[1, start:end] += amplitude * 0.8 * pulse

            masks["eye_movement"][start:end] = True

        # Muscle: short high-frequency bursts
        n_muscle = rng.integers(1, 4)

        for _ in range(n_muscle):
            start = rng.integers(0, max(1, n - fs))
            length = rng.integers(int(0.1 * fs), int(0.5 * fs))
            end = min(n, start + length)

            burst = rng.normal(0, 1, end - start)
            sos = butter(3, [20, 40], btype="bandpass",
                         fs=fs, output="sos")
            burst = sosfiltfilt(sos, burst)

            eeg[:, start:end] += rng.uniform(5, 15) * burst
            masks["muscle"][start:end] = True

        # Electrode drift: slow baseline movement
        drift = np.cumsum(rng.normal(0, 0.015, n))
        drift -= np.mean(drift)

        eeg[0] += drift
        eeg[1] += 0.7 * drift

        masks["electrode_drift"] = np.abs(drift) > 0.5

    truth = {
        "person_id": person_id,
        "session_id": session_id,
        "alpha_frequency_hz": alpha_frequency_session,
        "alpha_power_uv2": alpha_power_session,
        "alpha_component_rms_uv": float(np.sqrt(np.mean(shared_alpha ** 2))),
        "alpha_bandwidth_hz": alpha_bandwidth,
        "beta_power_uv2": beta_power_session,
        "one_over_f_exponent": exponent,
        "session_power_scale": session_power_scale,
        "channel_gains": channel_gains,
        "shared_fraction": shared_fraction
    }

    return eeg.astype(np.float32), truth, masks


if __name__ == "__main__":
    eeg, truth, masks = simulate(
        person_id="person_01",
        session_id="session_01",
        duration_s=60,
        fs=250,
        artifacts=True,
        seed=42
    )

    print("EEG shape:", eeg.shape)
    print("Truth:", truth)

    for name, mask in masks.items():
        print(name, "samples:", mask.sum())
