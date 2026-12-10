"""Download the four Kaggle datasets with kagglehub and record where they landed.

    pip install kagglehub
    python scripts/download_data.py

Needs a Kaggle account: https://www.kaggle.com/settings -> "Create New Token"
(put kaggle.json in ~/.kaggle/ or set KAGGLE_USERNAME / KAGGLE_KEY).
"""
import json
import os

import kagglehub

SLUGS = {
    "ravdess": "uwrfkaggler/ravdess-emotional-speech-audio",
    "tess": "ejlok1/toronto-emotional-speech-set-tess",
    "savee": "ejlok1/surrey-audiovisual-expressed-emotion-savee",
    "crema": "ejlok1/cremad",
}

paths = {}
for name, slug in SLUGS.items():
    print(f"Downloading {slug} ...")
    paths[name] = kagglehub.dataset_download(slug)
    print(f"  -> {paths[name]}")

os.makedirs("data", exist_ok=True)
with open(os.path.join("data", "paths.json"), "w", encoding="utf-8") as fh:
    json.dump(paths, fh, indent=2)
print("\nSaved data/paths.json - `python -m ser.train` will pick these up automatically.")
