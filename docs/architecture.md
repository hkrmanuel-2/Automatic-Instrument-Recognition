# Model Architecture

## Overview

The model is a modified **ResNet-18** convolutional neural network adapted for audio classification. Instead of processing raw audio waveforms, it treats audio as images — specifically **mel-spectrograms** — and applies image recognition techniques to identify instruments.

---

## Why ResNet-18?

ResNet-18 is a well-established image classification model known for being:
- Lightweight and fast to train
- Strong at recognising local visual patterns (edges, textures, shapes)
- Easy to fine-tune for new tasks

These properties transfer well to spectrograms, where instruments leave distinctive visual "fingerprints" in frequency and time.

---

## Modifications from Standard ResNet-18

Standard ResNet-18 expects 3-channel (RGB) images. Two changes were made:

| Layer | Standard ResNet-18 | This Model |
|---|---|---|
| Input Conv | 3-channel (RGB) | 1-channel (grayscale spectrogram) |
| Output FC | 1000 classes (ImageNet) | 11 classes (instruments) + Dropout(0.4) |

```python
# First conv layer changed from 3 → 1 input channel
backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

# Final layer replaced with a custom classifier
backbone.fc = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(512, 11)
)
```

The Dropout layer (rate = 0.4) helps prevent overfitting on the training data.

---

## Input / Output

| | Shape | Description |
|---|---|---|
| Input | `(1, 1, 128, 130)` | Batch × Channels × Mel bins × Time frames |
| Output | `(1, 11)` | Raw logits for each of the 11 instruments |

Logits are passed through a **sigmoid** function to produce probabilities between 0 and 1. A threshold of **0.5** is used to decide if an instrument is present.

---

## Multi-Label Classification

This is a **multi-label** problem — multiple instruments can be active in the same clip simultaneously. Unlike standard classification (one answer), the model outputs an independent probability for each instrument. This is why:

- **Sigmoid** is used instead of Softmax (each output is independent)
- **Binary Cross-Entropy** loss is used instead of Categorical Cross-Entropy
