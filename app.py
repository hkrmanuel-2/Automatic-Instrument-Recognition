import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
import librosa
import numpy as np
import tempfile
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

# ── Constants ────────────────────────────────────────────────────────────────

INSTRUMENTS = ['cel', 'cla', 'flu', 'gac', 'gel', 'org', 'pia', 'sax', 'tru', 'vio', 'voi']
INSTRUMENT_NAMES = {
    'cel': 'Cello',
    'cla': 'Clarinet',
    'flu': 'Flute',
    'gac': 'Acoustic Guitar',
    'gel': 'Electric Guitar',
    'org': 'Organ',
    'pia': 'Piano',
    'sax': 'Saxophone',
    'tru': 'Trumpet',
    'vio': 'Violin',
    'voi': 'Voice / Singing',
}
INSTRUMENT_EMOJIS = {
    'cel': '🎻',
    'cla': '🎵',
    'flu': '🪈',
    'gac': '🎸',
    'gel': '🎸',
    'org': '🎹',
    'pia': '🎹',
    'sax': '🎷',
    'tru': '🎺',
    'vio': '🎻',
    'voi': '🎤',
}
MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_model.pt")
THRESHOLD = 0.5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ── Model Definition ─────────────────────────────────────────────────────────

class InstrumentCNN(nn.Module):
    def __init__(self, num_classes=11):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


# ── Audio Preprocessing ───────────────────────────────────────────────────────

def audio_to_melspec(file_path):
    y, sr = librosa.load(file_path, sr=22050, duration=3.0, mono=True)
    target_len = 22050 * 3
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-9)
    return mel_db.astype("float32")


def plot_melspec(mel):
    fig, ax = plt.subplots(figsize=(8, 3))
    img = ax.imshow(mel, origin="lower", aspect="auto", cmap="magma")
    ax.set_title("Mel-Spectrogram", fontsize=13)
    ax.set_xlabel("Time")
    ax.set_ylabel("Mel Frequency Bin")
    plt.colorbar(img, ax=ax, format="%+2.0f dB")
    plt.tight_layout()
    return fig


# ── Model Loading ─────────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    model = InstrumentCNN().to(DEVICE)
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found at: `{MODEL_PATH}`")
        st.stop()
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model


# ── Prediction ────────────────────────────────────────────────────────────────

def predict(model, audio_path):
    mel = audio_to_melspec(audio_path)
    mel_tensor = torch.tensor(mel).unsqueeze(0).unsqueeze(0).to(DEVICE)  # (1, 1, 128, T)
    with torch.no_grad():
        logits = model(mel_tensor)
        probs = torch.sigmoid(logits)[0].cpu().numpy()
    results = {INSTRUMENTS[i]: float(probs[i]) for i in range(len(INSTRUMENTS))}
    return results, mel


# ── Streamlit UI ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Automatic Instrument Recognition",
    page_icon="🎼",
    layout="centered",
)

st.title("🎼 Automatic Instrument Recognition")
st.markdown(
    "Upload a short audio clip and the model will identify which musical instruments "
    "are present. Trained on the **IRMAS dataset** using a ResNet-18 CNN on mel-spectrograms."
)
st.divider()

model = load_model()

uploaded = st.file_uploader(
    "Upload an audio file",
    type=["wav", "mp3", "ogg", "flac", "m4a"],
    help="Upload a clip up to ~30 seconds. The model analyses the first 3 seconds.",
)

if uploaded is not None:
    # Save to a temp file so librosa can read it
    suffix = os.path.splitext(uploaded.name)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    st.audio(uploaded)

    with st.spinner("Analysing audio…"):
        try:
            probs, mel = predict(model, tmp_path)
        except Exception as e:
            st.error(f"Error processing audio: {e}")
            os.unlink(tmp_path)
            st.stop()
        finally:
            os.unlink(tmp_path)

    # ── Results ──────────────────────────────────────────────────────────────

    detected = {k: v for k, v in probs.items() if v >= THRESHOLD}
    sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)

    st.subheader("Detected Instruments")
    if detected:
        cols = st.columns(min(len(detected), 4))
        for i, (code, conf) in enumerate(
            sorted(detected.items(), key=lambda x: x[1], reverse=True)
        ):
            with cols[i % len(cols)]:
                st.metric(
                    label=f"{INSTRUMENT_EMOJIS[code]} {INSTRUMENT_NAMES[code]}",
                    value=f"{conf * 100:.1f}%",
                )
    else:
        st.info("No instrument detected above the confidence threshold (50%).")

    st.subheader("Confidence Scores")
    fig_bar, ax_bar = plt.subplots(figsize=(8, 4))
    codes, scores = zip(*sorted_probs)
    full_names = [INSTRUMENT_NAMES[c] for c in codes]
    colors = ["#2ecc71" if s >= THRESHOLD else "#95a5a6" for s in scores]
    bars = ax_bar.barh(full_names, scores, color=colors)
    ax_bar.axvline(THRESHOLD, color="#e74c3c", linestyle="--", linewidth=1.2, label=f"Threshold ({THRESHOLD})")
    ax_bar.set_xlim(0, 1)
    ax_bar.set_xlabel("Probability")
    ax_bar.legend(loc="lower right")
    ax_bar.invert_yaxis()
    plt.tight_layout()
    st.pyplot(fig_bar)
    plt.close(fig_bar)

    with st.expander("View Mel-Spectrogram"):
        fig_mel = plot_melspec(mel)
        st.pyplot(fig_mel)
        plt.close(fig_mel)

    st.divider()
    st.caption(
        "Model: ResNet-18 · Dataset: IRMAS · Classes: Cello, Clarinet, Flute, "
        "Acoustic Guitar, Electric Guitar, Organ, Piano, Saxophone, Trumpet, Violin, Voice"
    )
