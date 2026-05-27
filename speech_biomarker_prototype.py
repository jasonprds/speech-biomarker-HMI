"""
Speech Biomarker Prototype
===========================
HMI in Healthcare — Individual Project Report
Author : Iason Pardalis (BMET2410)

Description
-----------
This script demonstrates the extraction and visualisation of clinically
relevant acoustic features from a raw audio file. It is a proof-of-concept
prototype accompanying the report "Voice as a Biomarker: Speech-Based
Detection and Monitoring of Neurological and Psychiatric Conditions in
Clinical Practice".

Features extracted:
    - Mel-Frequency Cepstral Coefficients (MFCCs, 13 coefficients)
    - Fundamental Frequency (F0) contour via the YIN algorithm
    - Root Mean Square (RMS) energy envelope (used to identify voiced regions)

Output:
    A three-panel figure saved as 'output_figure.png', suitable for
    inclusion in the project report as Figure 2.

Dependencies:
    pip install librosa matplotlib numpy soundfile
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import librosa
import librosa.display
import warnings

warnings.filterwarnings("ignore")


# =============================================================================
# 1. AUDIO LOADING
# =============================================================================

def load_audio(filepath, target_sr=22050):
    """
    Load an audio file and resample to the target sample rate.

    Parameters
    ----------
    filepath : str
        Path to the audio file (.wav, .mp3, .ogg, etc.)
    target_sr : int
        Target sample rate in Hz (default: 22050 Hz)

    Returns
    -------
    y : np.ndarray
        Audio time series (mono)
    sr : int
        Sample rate
    """
    y, sr = librosa.load(filepath, sr=target_sr, mono=True)
    print(f"[INFO] Loaded audio: {filepath}")
    print(f"[INFO] Duration: {len(y) / sr:.2f} s | Sample rate: {sr} Hz")
    return y, sr


# =============================================================================
# 2. FEATURE EXTRACTION
# =============================================================================

def extract_mfcc(y, sr, n_mfcc=13, n_fft=512, hop_length=220, win_length=512):
    """
    Extract Mel-Frequency Cepstral Coefficients (MFCCs).

    MFCCs capture the spectral envelope of the vocal tract, reflecting
    articulatory characteristics relevant to pathology detection.

    Parameters
    ----------
    y          : audio time series
    sr         : sample rate
    n_mfcc     : number of MFCC coefficients (default: 13)
    n_fft      : FFT window size (default: 512 samples ~ 23 ms at 22050 Hz)
    hop_length : hop size between frames (default: 220 samples ~ 10 ms)
    win_length : analysis window length

    Returns
    -------
    mfccs : np.ndarray, shape (n_mfcc, T)
        MFCC matrix over time
    times : np.ndarray
        Time axis in seconds
    """
    mfccs = librosa.feature.mfcc(
        y=y, sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length
    )
    times = librosa.frames_to_time(
        np.arange(mfccs.shape[1]), sr=sr, hop_length=hop_length
    )
    print(f"[INFO] MFCCs extracted: {mfccs.shape[0]} coefficients x {mfccs.shape[1]} frames")
    return mfccs, times


def extract_f0(y, sr, hop_length=220, fmin=75, fmax=300):
    """
    Estimate the fundamental frequency (F0) contour using the YIN algorithm.

    F0 reflects pitch variability, a key prosodic marker. Reduced F0 range
    is consistently associated with depression and ALS-related dysarthria.

    Parameters
    ----------
    y          : audio time series
    sr         : sample rate
    hop_length : hop size (should match MFCC hop for aligned time axes)
    fmin       : minimum expected F0 in Hz (default: 75 Hz, lower bound for speech)
    fmax       : maximum expected F0 in Hz (default: 300 Hz, upper bound for speech)

    Returns
    -------
    f0     : np.ndarray
        F0 values in Hz (0 for unvoiced frames)
    voiced : np.ndarray (bool)
        Boolean mask — True for voiced frames
    times  : np.ndarray
        Time axis in seconds
    """
    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=fmin, fmax=fmax,
        sr=sr, hop_length=hop_length
    )
    # Replace NaN (unvoiced) with 0 for plotting
    f0_plot = np.where(np.isnan(f0), 0, f0)
    voiced = ~np.isnan(f0)
    times = librosa.frames_to_time(
        np.arange(len(f0)), sr=sr, hop_length=hop_length
    )
    voiced_frames = int(np.sum(voiced))
    print(f"[INFO] F0 extracted: {voiced_frames} voiced frames "
          f"({100 * voiced_frames / len(f0):.1f}% of total)")
    return f0_plot, voiced, times


def extract_rms(y, hop_length=220, frame_length=512):
    """
    Compute the RMS energy envelope to identify voiced and silent regions.

    RMS energy is used to contextualise F0 — low energy regions are
    typically pauses or silence, which are clinically informative in
    conditions like Alzheimer's disease (increased pause frequency).

    Parameters
    ----------
    y            : audio time series
    hop_length   : hop size
    frame_length : frame length in samples

    Returns
    -------
    rms   : np.ndarray
        RMS energy per frame (normalised to [0, 1])
    times : np.ndarray (not returned directly; shared with F0 times)
    """
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    rms_norm = rms / (rms.max() + 1e-8)  # normalise, avoid division by zero
    return rms_norm


# =============================================================================
# 3. VISUALISATION
# =============================================================================

def plot_features(mfccs, mfcc_times, f0, f0_voiced, f0_times, rms,
                  output_path="output_figure.png"):
    """
    Generate a three-panel clinical feature visualisation.

    Panel 1 — MFCC heatmap: spectral envelope over time.
    Panel 2 — F0 contour: pitch trajectory with voiced/unvoiced distinction.
    Panel 3 — RMS energy: speech activity and pause distribution.

    Parameters
    ----------
    mfccs       : MFCC matrix (n_mfcc x T)
    mfcc_times  : time axis for MFCCs
    f0          : F0 values (Hz)
    f0_voiced   : boolean voiced mask
    f0_times    : time axis for F0
    rms         : normalised RMS energy
    output_path : path to save the output figure
    """

    # --- Layout ---
    fig = plt.figure(figsize=(12, 9), facecolor="#FAFAFA")
    fig.suptitle(
        "Speech Feature Extraction — Clinical Biomarker Prototype\n"
        "HMI in Healthcare | Iason Pardalis (BMET2410)",
        fontsize=13, fontweight="bold", color="#2C3E50", y=0.98
    )

    gs = gridspec.GridSpec(3, 1, figure=fig, hspace=0.55,
                           top=0.91, bottom=0.07, left=0.09, right=0.97)

    # Shared x-axis range
    x_max = mfcc_times[-1]

    # ---- Panel 1: MFCC Heatmap ----
    ax1 = fig.add_subplot(gs[0])
    img = librosa.display.specshow(
        mfccs, x_axis="time", ax=ax1,
        sr=22050, hop_length=220,
        cmap="coolwarm"
    )
    ax1.set_title("Mel-Frequency Cepstral Coefficients (MFCCs)",
                  fontsize=11, color="#2C3E50", pad=6)
    ax1.set_ylabel("MFCC Coefficient", fontsize=9)
    ax1.set_xlabel("")
    ax1.set_xlim(0, x_max)
    ax1.tick_params(labelsize=8)
    cbar1 = fig.colorbar(img, ax=ax1, pad=0.01)
    cbar1.ax.tick_params(labelsize=7)
    cbar1.set_label("Amplitude", fontsize=8)

    # Annotation
    ax1.text(
        0.01, 0.92,
        "Captures vocal tract shape — articulatory precision marker",
        transform=ax1.transAxes, fontsize=7.5,
        color="#555555", style="italic"
    )

    # ---- Panel 2: F0 Contour ----
    ax2 = fig.add_subplot(gs[1])

    # Plot unvoiced regions as faint grey baseline
    ax2.fill_between(f0_times, 0, 50, alpha=0.08, color="grey",
                     label="Unvoiced / silence")

    # Plot F0 for voiced frames only
    f0_voiced_vals = np.where(f0_voiced, f0, np.nan)
    ax2.plot(f0_times, f0_voiced_vals, color="#E74C3C", linewidth=1.2,
             label="F0 — voiced frames")

    # Mark mean F0
    mean_f0 = np.nanmean(f0_voiced_vals)
    ax2.axhline(mean_f0, color="#E74C3C", linewidth=0.8,
                linestyle="--", alpha=0.6, label=f"Mean F0: {mean_f0:.1f} Hz")

    ax2.set_title("Fundamental Frequency (F0) Contour — Pitch Trajectory",
                  fontsize=11, color="#2C3E50", pad=6)
    ax2.set_ylabel("Frequency (Hz)", fontsize=9)
    ax2.set_xlabel("")
    ax2.set_xlim(0, x_max)
    ax2.set_ylim(0, 350)
    ax2.tick_params(labelsize=8)
    ax2.legend(fontsize=7.5, loc="upper right", framealpha=0.7)
    ax2.text(
        0.01, 0.92,
        "Reduced F0 variability is a key marker of depression and ALS dysarthria",
        transform=ax2.transAxes, fontsize=7.5,
        color="#555555", style="italic"
    )

    # ---- Panel 3: RMS Energy ----
    ax3 = fig.add_subplot(gs[2])
    rms_times = librosa.frames_to_time(
        np.arange(len(rms)), sr=22050, hop_length=220
    )
    ax3.fill_between(rms_times, rms, alpha=0.4, color="#2980B9")
    ax3.plot(rms_times, rms, color="#2980B9", linewidth=0.9)

    # Silence threshold line
    silence_thresh = 0.05
    ax3.axhline(silence_thresh, color="#E67E22", linewidth=0.9,
                linestyle="--", alpha=0.8, label=f"Silence threshold ({silence_thresh})")

    ax3.set_title("RMS Energy Envelope — Speech Activity and Pause Distribution",
                  fontsize=11, color="#2C3E50", pad=6)
    ax3.set_ylabel("Normalised Energy", fontsize=9)
    ax3.set_xlabel("Time (seconds)", fontsize=9)
    ax3.set_xlim(0, x_max)
    ax3.set_ylim(0, 1.05)
    ax3.tick_params(labelsize=8)
    ax3.legend(fontsize=7.5, loc="upper right", framealpha=0.7)
    ax3.text(
        0.01, 0.92,
        "Increased pause frequency and duration are early markers of Alzheimer's disease",
        transform=ax3.transAxes, fontsize=7.5,
        color="#555555", style="italic"
    )

    plt.savefig(output_path, dpi=180, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"[INFO] Figure saved to: {output_path}")
    plt.close()


# =============================================================================
# 4. SUMMARY STATISTICS
# =============================================================================

def print_summary(mfccs, f0, f0_voiced, rms):
    """
    Print a concise summary of extracted features to the console.
    In a clinical deployment, these values would be stored longitudinally
    and compared against the patient's personal baseline.
    """
    f0_voiced_vals = f0[f0_voiced]
    silence_ratio = np.sum(rms < 0.05) / len(rms)

    print("\n" + "=" * 50)
    print("  EXTRACTED FEATURE SUMMARY")
    print("=" * 50)
    print(f"  MFCCs         : {mfccs.shape[0]} coefficients extracted")
    print(f"  MFCC mean     : {np.mean(mfccs):.3f}  (std: {np.std(mfccs):.3f})")
    print(f"  F0 mean       : {np.mean(f0_voiced_vals):.1f} Hz")
    print(f"  F0 std dev    : {np.std(f0_voiced_vals):.1f} Hz  "
          f"[↓ reduced = possible depression / ALS marker]")
    print(f"  F0 range      : {np.min(f0_voiced_vals):.1f} – "
          f"{np.max(f0_voiced_vals):.1f} Hz")
    print(f"  Silence ratio : {silence_ratio:.1%}  "
          f"[↑ elevated = possible Alzheimer's marker]")
    print("=" * 50)
    print("  NOTE: Values above are from a single session.")
    print("  Clinical utility requires longitudinal comparison")
    print("  against the patient's personal baseline.")
    print("=" * 50 + "\n")


# =============================================================================
# 5. MAIN PIPELINE
# =============================================================================

def run_pipeline(audio_path, output_path="output_figure.png"):
    """
    Run the full feature extraction and visualisation pipeline.

    Parameters
    ----------
    audio_path  : str — path to input audio file
    output_path : str — path to save output figure
    """
    print("\n[START] Speech Biomarker Prototype")
    print(f"        Input : {audio_path}")
    print(f"        Output: {output_path}\n")

    # Step 1 — Load audio
    y, sr = load_audio(audio_path)

    # Step 2 — Extract features
    mfccs, mfcc_times = extract_mfcc(y, sr)
    f0, f0_voiced, f0_times = extract_f0(y, sr)
    rms = extract_rms(y)

    # Step 3 — Visualise
    plot_features(mfccs, mfcc_times, f0, f0_voiced, f0_times, rms,
                  output_path=output_path)

    # Step 4 — Summary
    print_summary(mfccs, f0, f0_voiced, rms)

    print("[DONE] Pipeline complete.\n")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    # To use with your own audio file, replace the path below:
    # run_pipeline("path/to/your/audio.wav", output_path="output_figure.png")

    # Default: uses a synthetic speech-like signal for demonstration
    import soundfile as sf

    print("[INFO] Generating synthetic speech signal for demonstration...")

    sr = 22050
    duration = 10
    t = np.linspace(0, duration, sr * duration)

    # Simulate voiced speech: fundamental ~130 Hz + harmonics (male speech range)
    voiced_signal = (
        np.sin(2 * np.pi * 130 * t) +
        0.5 * np.sin(2 * np.pi * 260 * t) +
        0.3 * np.sin(2 * np.pi * 390 * t) +
        0.15 * np.sin(2 * np.pi * 520 * t)
    )

    # Amplitude envelope: simulates natural speech rhythm with pauses
    envelope = np.clip(
        0.6 + 0.4 * np.sin(2 * np.pi * 1.8 * t) +
        0.2 * np.sin(2 * np.pi * 0.5 * t), 0, 1
    )

    # Insert two silence regions to simulate pause events (Alzheimer's marker)
    envelope[int(2.5 * sr):int(3.2 * sr)] = 0.0   # pause at ~2.5s
    envelope[int(6.8 * sr):int(7.6 * sr)] = 0.0   # pause at ~6.8s

    signal = (voiced_signal * envelope * 0.3).astype(np.float32)
    signal += np.random.normal(0, 0.008, len(signal)).astype(np.float32)

    demo_path = "/tmp/demo_speech.wav"
    sf.write(demo_path, signal, sr)
    print(f"[INFO] Synthetic signal saved to {demo_path}")

    run_pipeline(demo_path, output_path="output_figure.png")
