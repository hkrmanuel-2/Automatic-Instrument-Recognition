# Setup Guide

## Prerequisites

- Python 3.8 or higher
- `best_model.pt` (the trained model weights file)

---

## Option 1 — Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/your-username/automatic-instrument-recognition.git
cd automatic-instrument-recognition
```

### 2. Create a virtual environment (recommended)

```bash
# Create
python -m venv venv

# Activate — Windows
venv\Scripts\activate

# Activate — macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install streamlit torch torchvision torchaudio librosa numpy matplotlib
```

### 4. Confirm `best_model.pt` is present

```
automatic-instrument-recognition/
├── app.py
├── best_model.pt   ← must be here
└── ...
```

If you don't have the model weights, see the [Training Guide](training.md) to retrain from scratch.

### 5. Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Option 2 — Deploy on Streamlit Community Cloud

[Streamlit Community Cloud](https://streamlit.io/cloud) lets you host the app for free with a public URL.

### 1. Push your code to GitHub

Make sure your repository contains:
```
├── app.py
├── best_model.pt
└── requirements.txt
```

### 2. Create `requirements.txt`

```txt
streamlit
torch
torchvision
torchaudio
librosa
numpy
matplotlib
```

> **Note on model size:** `best_model.pt` is ~45 MB. GitHub has a 100 MB file size limit, so it should upload fine. If it grows larger in future versions, use [Git LFS](https://git-lfs.com/).

### 3. Deploy

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub
2. Click **New app**
3. Select your repository, branch, and set the main file path to `app.py`
4. Click **Deploy**

Streamlit will install dependencies from `requirements.txt` and launch the app automatically. You'll get a public URL to share.

### 4. Redeployment

Any push to your GitHub repository will automatically trigger a redeployment.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'librosa'`**
Run `pip install librosa` and restart the app.

**`Model file not found`**
Make sure `best_model.pt` is in the same directory as `app.py`.

**`RuntimeError: size mismatch`**
The model weights don't match the architecture defined in `app.py`. Make sure you're using the weights from this project and haven't modified the `InstrumentCNN` class.

**App is slow on first load**
The model is loaded into memory on first run. Subsequent predictions are fast. This is normal behaviour.
