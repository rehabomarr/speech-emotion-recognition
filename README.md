# Speech Emotion Recognition (SER)

Classifies the emotion in a speech clip using classic machine learning on
hand-crafted audio features. Trained on four public datasets combined:

| Dataset | Speakers | Notes |
|---|---|---|
| [RAVDESS](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio) | 24 actors | "calm" merged into "neutral" |
| [TESS](https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess) | 2 actresses | "pleasant surprise" -> surprise |
| [SAVEE](https://www.kaggle.com/datasets/ejlok1/surrey-audiovisual-expressed-emotion-savee) | 4 male speakers | |
| [CREMA-D](https://www.kaggle.com/datasets/ejlok1/cremad) | 91 actors | no "surprise" class |

**Classes (7):** angry, disgust, fear, happy, neutral, sad, surprise

## Pipeline

```
.wav -> load (22.05 kHz mono) -> [optional denoise] -> trim silence -> peak-normalise
     -> features (MFCC mean/std, delta-MFCC, chroma, spectral contrast, log-mel,
                  ZCR, RMS, centroid, rolloff, bandwidth)  = 213 values / clip
     -> StandardScaler -> classifier
```

Seven classifiers are compared (Naive Bayes, Logistic Regression, KNN, SVM-RBF,
Random Forest, Bagging, MLP). The winner is chosen on a **validation** set, refit
on train+val, and scored **once** on a held-out test set.

### Why the split is speaker-independent
Random splits put the same actor in both train and test, so the model can
partly "recognise the person" and scores look better than they really are.
By default no actor appears in more than one of train / val / test.
Use `--split random` to see the (inflated) number for comparison.

## Setup

```bash
git clone <your-repo-url>
cd speech-emotion-recognition
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Get the data
Option A - automatic (needs a free Kaggle API token):
```bash
python scripts/download_data.py
```
Option B - already downloaded? Pass the folders:
```bash
python -m ser.train --ravdess "D:/data/ravdess" --tess "D:/data/tess" \
                    --savee "D:/data/savee/ALL" --crema "D:/data/crema/AudioWAV"
```

## Usage

```bash
python -m ser.train                 # speaker-independent split (recommended)
python -m ser.train --split random  # random split, for comparison
python -m ser.train --denoise       # noisereduce on every clip (much slower)
python -m ser.train --limit 1500    # quick test on a subset

python -m ser.predict some_clip.wav
```

Feature extraction is the slow step; it is cached in `cache/` so re-runs
and model experiments are fast.

Outputs go to `reports/`: `metrics.json`, `model_comparison.csv/.png`,
`classification_report.txt`, `confusion_matrix.png`, `data_distribution.png`.
The trained model is saved to `models/ser_model.joblib`.

## Results

> Run `python -m ser.train` and paste your numbers here.

| Split | Best model | Test accuracy | Test macro-F1 |
|---|---|---|---|
| speaker-independent | | | |
| random (inflated) | | | |

## Project layout

```
ser/data.py        dataset parsers + metadata table (incl. speaker ids)
ser/features.py    audio loading + feature extraction (shared by train & predict)
ser/train.py       split, model comparison, evaluation, saving
ser/predict.py     inference on new audio
scripts/download_data.py   Kaggle download helper
```

## Limitations
- Datasets are **acted** emotion in studio conditions; accuracy on real-world
  speech will be lower.
- Mostly English, North-American speakers.
- Classes are imbalanced across datasets (e.g. CREMA-D has no "surprise").

## License
MIT
