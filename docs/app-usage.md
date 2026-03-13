# App Usage Guide

## Running the App

**1. Install dependencies**

```bash
pip install streamlit torch torchvision torchaudio librosa numpy matplotlib
```

**2. Make sure `best_model.pt` is in the same folder as `app.py`**

```
Automatic Instrument Recognition/
├── app.py
├── best_model.pt   ← required
└── ...
```

**3. Launch**

```bash
streamlit run app.py
```

**4. Open your browser** at `http://localhost:8501`

---

## Using the App

### Step 1 — Upload Audio
Click **Browse files** and select an audio clip. Supported formats:

| Format | Extension |
|--------|-----------|
| WAV    | `.wav`    |
| MP3    | `.mp3`    |
| OGG    | `.ogg`    |
| FLAC   | `.flac`   |
| M4A    | `.m4a`    |

> The model only analyses the **first 3 seconds** of the clip. For best results, use a clip where the instruments are clearly audible from the start.

### Step 2 — Listen
An audio player appears so you can play back the uploaded clip before seeing results.

### Step 3 — View Results

**Detected Instruments**
Instruments with a confidence score above **50%** are shown as metric cards with their confidence percentage.

**Confidence Scores Chart**
A horizontal bar chart shows the model's confidence for all 11 instruments:
- Green bars = detected (above threshold)
- Grey bars = not detected
- Red dashed line = 50% threshold

**Mel-Spectrogram**
Expand the "View Mel-Spectrogram" section to see the actual image the model analysed.

---

## Tips for Best Results

- Use **clean recordings** with minimal background noise
- Clips where one or two instruments are prominent work best
- The model was trained on **musical instrument sounds**, not sound effects or speech
- Very short clips (under 1 second) will be padded with silence, which may affect accuracy

---

## Confidence Threshold

The default threshold is **0.5 (50%)**. An instrument is marked as "detected" if the model assigns it a probability of 50% or higher.

This can be adjusted in `app.py`:

```python
THRESHOLD = 0.5  # change this value
```

Lowering it will detect more instruments but may increase false positives. Raising it makes the model more conservative.
