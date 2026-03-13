# Training

## Setup

Training was done in **Google Colab** with GPU acceleration (CUDA). The IRMAS dataset was stored in Google Drive and mounted at runtime.

---

## Hyperparameters

| Parameter      | Value                        |
|----------------|------------------------------|
| Architecture   | ResNet-18 (modified)         |
| Epochs         | 20                           |
| Batch size     | 32                           |
| Optimizer      | AdamW                        |
| Learning rate  | 3e-4                         |
| Loss function  | BCEWithLogitsLoss            |
| Dropout        | 0.4                          |
| Input size     | 128 mel bins × ~130 frames   |
| Pretrained     | Yes (ImageNet weights)       |

---

## Loss Function

**Binary Cross-Entropy with Logits (BCEWithLogitsLoss)** was used because this is a multi-label classification task — each instrument is treated as an independent binary yes/no decision.

BCEWithLogitsLoss combines a sigmoid activation with binary cross-entropy in a numerically stable way, making it the standard choice for multi-label problems.

---

## Training Loop

For each epoch:
1. Model is set to **train mode** — gradients are computed, dropout is active
2. Each batch of mel-spectrograms is fed forward through the network
3. Loss is computed against the ground truth labels
4. Gradients are backpropagated and weights updated via AdamW
5. Model is set to **eval mode** — dropout is disabled
6. Validation loss is computed without gradient tracking

---

## Training Progress

| Epoch | Train Loss | Val Loss |
|-------|-----------|----------|
| 1     | 0.2351    | 0.1892   |
| 2     | 0.1455    | 0.1657   |
| 3     | 0.1003    | 0.1492   |
| 5     | 0.0440    | 0.1441   |
| 10    | 0.0096    | 0.1633   |
| 15    | 0.0140    | 0.1891   |
| 20    | 0.0114    | 0.1906   |

Training loss decreased steadily. Validation loss plateaued around epoch 5, suggesting the model learned most of what it could by then. The gap between train and val loss indicates some overfitting — the Dropout layer helps mitigate this.

---

## Saving the Model

After training, only the **model weights** (state dictionary) are saved — not the full model object. This is standard PyTorch practice and keeps the file small.

```python
torch.save(model.state_dict(), "best_model.pt")
```

To reload the model later, the architecture must be defined first and then the weights loaded into it — which is exactly what `app.py` does at startup.

---

## To Retrain

1. Open `Automatic_Instrument_Recognition.ipynb` in Google Colab
2. Mount your Google Drive and point `ROOT` to your copy of the IRMAS training data
3. Run all cells in order
4. Download the saved `best_model.pt` from the `models/` folder
