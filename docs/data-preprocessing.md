# Data & Preprocessing

## Dataset — IRMAS

The model was trained on the **IRMAS (Instrument Recognition in Musical Audio Signals)** dataset, a public benchmark for instrument recognition research.

- **Source:** Universitat Pompeu Fabra (UPF), Music Technology Group
- **Link:** https://www.upf.edu/web/mtg/irmas
- **Total clips:** 6,705
- **Clip length:** 3 seconds each
- **Format:** WAV, mono, 44.1 kHz

### Class Distribution

| Instrument      | Clips |
|-----------------|-------|
| Voice / Singing | 778   |
| Electric Guitar | 760   |
| Piano           | 721   |
| Organ           | 682   |
| Acoustic Guitar | 637   |
| Saxophone       | 626   |
| Violin          | 580   |
| Trumpet         | 577   |
| Clarinet        | 505   |
| Flute           | 451   |
| Cello           | 388   |

### Train / Val / Test Split

| Split | Size  | Percentage |
|-------|-------|------------|
| Train | 5,364 | 80%        |
| Val   | 670   | 10%        |
| Test  | 671   | 10%        |

Splits were stratified by instrument label to ensure balanced representation across all sets.

---

## Audio Preprocessing Pipeline

Every audio clip goes through the same pipeline before being fed to the model:

```
WAV file
   │
   ▼
Load at 22,050 Hz (mono, 3 seconds)
   │
   ▼
Pad with zeros if shorter than 3 seconds
   │
   ▼
Mel-Spectrogram (128 mel bins)
   │
   ▼
Convert to decibels (power_to_db)
   │
   ▼
Normalize (zero mean, unit variance)
   │
   ▼
Float32 tensor → shape (1, 128, 130)
```

### Step-by-Step

**1. Load Audio**
Audio is resampled to 22,050 Hz and converted to mono. Only the first 3 seconds are used.

**2. Pad Short Clips**
If a clip is shorter than 3 seconds (66,150 samples), zeros are appended to reach the target length.

**3. Mel-Spectrogram**
The waveform is transformed into a mel-spectrogram using 128 mel filter banks. This gives a 2D image where:
- Rows = frequency bands (low → high)
- Columns = time frames

**4. Convert to Decibels**
Raw power values are converted to decibels (`librosa.power_to_db`), which better matches human perception of loudness.

**5. Normalize**
The spectrogram is standardized to have zero mean and unit variance. This stabilizes training and ensures consistent input scale regardless of recording volume.

---

## Why Mel-Spectrograms?

The mel scale is a perceptual scale of pitch that mirrors how humans hear sound — it compresses high frequencies and expands low ones. This makes mel-spectrograms more information-efficient for music tasks than regular spectrograms, and is standard practice in audio deep learning.
