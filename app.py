"""
Streamlit demo app for deepfake audio detection.

Usage (from the project root):

    streamlit run app.py

Upload an audio file and the model will predict whether it is
**real** or **fake**, and show the prediction accuracy (confidence).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import streamlit as st
import torch

from features.feature_pipeline import extract_features
from models.fusion_model import DeepfakeDetector, ModelConfig


SR = 16_000  # expected sample rate for the feature pipeline

# Supported extensions and their MIME types for st.audio (avoids NoneType.encode)
AUDIO_ACCEPTED = ["wav", "mp3", "flac"]
AUDIO_MIMETYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
}


def get_audio_mimetype(filename: Optional[str]) -> str:
    """Infer audio mimetype from filename; default to wav for safety."""
    if not filename:
        return "audio/wav"
    ext = Path(filename).suffix.lstrip(".").lower()
    return AUDIO_MIMETYPES.get(ext, "audio/wav")


def read_and_validate_upload(uploaded_file) -> Optional[bytes]:
    """
    Read uploaded file to bytes and validate for playback + prediction.
    Returns None if invalid; otherwise returns byte content (single read).
    """
    if uploaded_file is None:
        return None
    try:
        raw = uploaded_file.read()
    except Exception:
        return None
    if raw is None or len(raw) == 0:
        return None
    return raw


@st.cache_resource(show_spinner=False)
def load_model() -> tuple[DeepfakeDetector, torch.device]:
    """Load the trained DeepfakeDetector and return (model, device)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_cfg = ModelConfig(num_classes=2)
    model = DeepfakeDetector(model_cfg).to(device)

    # Checkpoint path (relative to this file).
    ckpt_path = Path(__file__).parent / "checkpoints" / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt_path}. "
            "Make sure you have trained the model and saved best_model.pt "
            "under the 'checkpoints' folder."
        )

    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    return model, device


def preprocess_waveform(file_bytes: bytes) -> np.ndarray:
    """Load, resample and normalise an uploaded audio file."""
    # librosa can read from a file-like object, so wrap the bytes.
    with io.BytesIO(file_bytes) as buf:
        waveform, sr = librosa.load(buf, sr=SR, mono=True)

    if waveform.size == 0:
        raise ValueError("Uploaded audio is empty.")

    # Peak normalisation to [-1, 1]
    peak = float(np.abs(waveform).max())
    if peak > 0:
        waveform = waveform / peak

    return waveform.astype(np.float32)


def predict_real_or_fake(file_bytes: bytes) -> tuple[str, float, float]:
    """
    Run the full pipeline on the uploaded audio.

    Returns:
        label: "Real" or "Fake"
        p_real: probability of real speech
        p_fake: probability of fake / spoofed speech
    """
    waveform = preprocess_waveform(file_bytes)

    # Extract all features for a single sample
    features = extract_features(waveform, sample_rate=SR)

    # Build batch dimension expected by DeepfakeDetector
    spectrogram = features["spectrogram"].unsqueeze(0)  # (1, 1, 80, T_spec)
    mfcc = features["mfcc"].unsqueeze(0)  # (1, T_mfcc, 39)
    prosody = features["prosody"].unsqueeze(0)  # (1, 24)
    phase = features["phase"].unsqueeze(0)  # (1, 32)
    wav2vec = features["wav2vec"].unsqueeze(0)  # (1, 1024)

    model, device = load_model()

    spectrogram = spectrogram.to(device)
    mfcc = mfcc.to(device)
    prosody = prosody.to(device)
    phase = phase.to(device)
    wav2vec = wav2vec.to(device)

    with torch.no_grad():
        probs = model.predict_proba(
            spectrogram,
            mfcc,
            prosody,
            phase,
            wav2vec,
        )[0]

    p_real = float(probs[0].cpu())
    p_fake = float(probs[1].cpu())

    label = "Real" if p_real >= p_fake else "Fake"
    return label, p_real, p_fake


def main() -> None:
    st.set_page_config(
        page_title="Deepfake Audio Detector",
        page_icon="🔊",
        layout="centered",
    )

    st.title("Deepfake Audio Detector")
    st.markdown(
        "Upload an audio file to get a **Real** or **Fake** prediction and "
        "the model **accuracy** (confidence)."
    )

    with st.expander("Instructions", expanded=False):
        st.markdown(
            "- **Supported formats**: WAV, MP3, FLAC.\n"
            f"- **Sample rate**: audio is automatically resampled to {SR} Hz.\n"
            "- **Tip**: Use clips of a few seconds for faster predictions."
        )

    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=AUDIO_ACCEPTED,
        help="Accepted: .wav, .mp3, .flac",
    )

    # Robust pattern: read once to bytes, validate, then use bytes everywhere
    file_bytes: Optional[bytes] = None
    if uploaded_file is not None:
        file_bytes = read_and_validate_upload(uploaded_file)
        if file_bytes is None:
            st.error("Invalid or empty file. Please upload a valid audio file.")
        else:
            mimetype = get_audio_mimetype(uploaded_file.name)
            st.audio(file_bytes, format=mimetype)

            if st.button("Analyse audio", type="primary"):
                with st.spinner("Running deepfake detector..."):
                    try:
                        label, p_real, p_fake = predict_real_or_fake(file_bytes)
                    except Exception as exc:
                        st.error(f"Prediction failed: {exc}")
                    else:
                        confidence = p_real if label == "Real" else p_fake
                        accuracy_pct = confidence * 100

                        st.subheader("Result")
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Prediction", label)
                        with col2:
                            st.metric("Accuracy", f"{accuracy_pct:.1f}%")

                        st.markdown("**Class probabilities**")
                        st.progress(p_fake, text=f"Fake: {p_fake:.1%}")
                        st.progress(p_real, text=f"Real: {p_real:.1%}")


if __name__ == "__main__":
    main()

