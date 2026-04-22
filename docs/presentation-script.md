# Automatic Instrument Recognition — Presentation Script

Target length: ~7–9 minutes. Keep tone conversational. Numbers in brackets indicate the matching slide in `presentation.pen`.

---

## Slide 1 — Title [1]

"Hi everyone, I'm going to walk you through **Automatic Instrument Recognition** — a deep learning system that listens to a piece of music and tells you which instruments are playing, even when several are playing at the same time."

---

## Slide 2 — The Problem [2]

"Identifying instruments by ear is intuitive for humans but difficult for machines. Raw audio is a dense, one-dimensional signal, and in real music, multiple instruments overlap in time and frequency. Existing tools either focus on a single predominant instrument or require clean, isolated tracks. We wanted a model that handles **polyphonic, real-world clips** and assigns **multiple labels** per sample."

---

## Slide 3 — Our Approach [3]

"Our core idea is to reframe audio as an image problem. We convert every clip into a **mel-spectrogram** — a visual representation of frequency over time — and then use a **ResNet-18 CNN** to classify which instruments appear. This lets us reuse decades of progress in computer vision for an audio task."

Pipeline: `Audio → Mel-Spectrogram → ResNet-18 → Instrument predictions`

---

## Slide 4 — Dataset: IRMAS [4]

"We trained on the **IRMAS dataset** from Universitat Pompeu Fabra — over 6,700 labelled three-second clips spanning 11 instrument classes: cello, clarinet, flute, acoustic guitar, electric guitar, organ, piano, saxophone, trumpet, violin, and voice. The dataset was split 80% training, 10% validation, 10% test."

---

## Slide 5 — Preprocessing Pipeline [5]

"Each audio clip is resampled to 22,050 Hz, trimmed or padded to 3 seconds, then transformed into a mel-spectrogram with 128 mel bands. We normalize and convert to decibel scale — the output is a single-channel image the CNN can consume directly."

---

## Slide 6 — Model Architecture [6]

"We use **ResNet-18**, modified in two places: the first convolutional layer accepts one channel instead of three (since spectrograms are grayscale), and the final fully-connected layer outputs 11 logits — one per instrument. We use **Binary Cross-Entropy with Logits** loss so the model can predict multiple instruments independently rather than choosing just one."

---

## Slide 7 — Training Setup [7]

"- Optimizer: **AdamW**, learning rate 3e-4
- Epochs: **20**
- Batch size: 32
- Environment: Google Colab with a T4 GPU

Training took roughly an hour end-to-end."

---

## Slide 8 — Results [8]

"On the held-out test set of 671 samples:

- Micro F1: **0.72**
- Macro F1: **0.70**
- Weighted F1: **0.72**

Per-instrument highlights: **Voice 0.90**, **Piano 0.81**, **Acoustic Guitar 0.78**. The weaker classes were clarinet and organ — both under-represented in the training set."

---

## Slide 9 — The Web App [9]

"We wrapped the model in a **Streamlit** app. A user uploads any audio file, the app computes the spectrogram on the fly, runs inference, and displays confidence scores per instrument with an adjustable threshold slider. It runs locally or on Streamlit Cloud."

*(Live demo if time permits: upload a clip, show the bar chart of predictions.)*

---

## Slide 10 — Limitations & Future Work [10]

"Current limitations:
- Fixed 3-second window — longer pieces are chunked and averaged
- Trained on Western instruments only
- Class imbalance hurts rare-instrument recall

Next steps: **data augmentation** (pitch shift, time stretch, mixup), **attention-based architectures** like AST, and expanding to non-Western instruments."

---

## Slide 11 — Thank You [11]

"That's the project. Code, model weights, and documentation are in the repo. Happy to take questions."
