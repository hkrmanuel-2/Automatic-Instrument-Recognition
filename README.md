# 🎼 Automatic Instrument Recognition

A deep learning system that listens to a music clip and identifies which instruments are playing — even when multiple instruments are present at the same time.

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![Framework](https://img.shields.io/badge/framework-PyTorch-orange)
![UI](https://img.shields.io/badge/UI-Streamlit-red)

---

## How It Works

Raw audio is hard for a neural network to process directly. Instead, the audio is converted into a **mel-spectrogram** — a visual representation of sound that shows how different frequencies change over time. This turns the audio problem into an image recognition problem.

A **ResNet-18** convolutional neural network (CNN) is then used to analyse these spectrogram images and classify which instruments are present. The model was trained on the [IRMAS dataset](https://www.upf.edu/web/mtg/irmas) containing over 6,700 labelled audio clips.

```
Audio file → Mel-Spectrogram (image) → ResNet-18 CNN → Instrument predictions
```

---

## Recognized Instruments

| Code | Instrument       |
|------|-----------------|
| cel  | Cello           |
| cla  | Clarinet        |
| flu  | Flute           |
| gac  | Acoustic Guitar |
| gel  | Electric Guitar |
| org  | Organ           |
| pia  | Piano           |
| sax  | Saxophone       |
| tru  | Trumpet         |
| vio  | Violin          |
| voi  | Voice / Singing |

---

## Model Performance

Evaluated on a held-out test set of 671 samples:

| Metric        | Score |
|---------------|-------|
| Micro F1      | 0.72  |
| Macro F1      | 0.70  |
| Weighted F1   | 0.72  |

Notable results: Voice (F1: 0.90), Piano (F1: 0.81), Acoustic Guitar (F1: 0.78).

---

## Project Structure

```
Automatic Instrument Recognition/
├── app.py                                   # Streamlit web app
├── best_model.pt                            # Trained model weights
├── Automatic_Instrument_Recognition.ipynb   # Training notebook
├── requirements.txt                         # Python dependencies
├── LICENSE
├── README.md
└── docs/
    ├── setup.md                             # Local & cloud deployment guide
    ├── app-usage.md                         # How to use the app
    ├── architecture.md                      # Model architecture details
    ├── data-preprocessing.md               # Dataset & preprocessing pipeline
    └── training.md                          # Training details & results
```

---

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

For full setup instructions including Streamlit Cloud deployment, see the **[Setup Guide](docs/setup.md)**.

---

## Documentation

| Document | Description |
|---|---|
| [Setup Guide](docs/setup.md) | How to run locally or deploy to Streamlit Cloud |
| [App Usage](docs/app-usage.md) | How to use the web app, tips, and threshold tuning |
| [Model Architecture](docs/architecture.md) | ResNet-18 design, modifications, and I/O details |
| [Data & Preprocessing](docs/data-preprocessing.md) | IRMAS dataset, mel-spectrogram pipeline |
| [Training](docs/training.md) | Hyperparameters, training loop, and results |

---

## Training

The model was trained in Google Colab using the IRMAS training dataset. Key details:

- **Architecture:** ResNet-18 (modified for single-channel spectrogram input)
- **Loss:** Binary Cross-Entropy with Logits (multi-label classification)
- **Optimizer:** AdamW (lr = 3e-4)
- **Epochs:** 20
- **Train / Val / Test split:** 80% / 10% / 10%

To retrain, open `Automatic_Instrument_Recognition.ipynb` in Google Colab and run all cells. See the [Training Guide](docs/training.md) for details.

---

## Dataset

[IRMAS (Instrument Recognition in Musical Audio Signals)](https://www.upf.edu/web/mtg/irmas) — a dataset of 3-second audio excerpts with labels for the predominant instrument.

---

## License

This project is open source and available under the [MIT License](LICENSE).
