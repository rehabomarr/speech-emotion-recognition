"""Predict the emotion of one or more audio files.

    python -m ser.predict path/to/audio.wav [more.wav ...]
"""
import argparse
import os

import joblib
import numpy as np

from ser.features import extract_features


def predict(paths, model_path=os.path.join("models", "ser_model.joblib")):
    bundle = joblib.load(model_path)
    pipe, denoise = bundle["pipeline"], bundle["denoise"]
    results = []
    for p in paths:
        x = extract_features(p, denoise=denoise).reshape(1, -1)
        label = pipe.predict(x)[0]
        probs = None
        if hasattr(pipe, "predict_proba"):
            pr = pipe.predict_proba(x)[0]
            probs = dict(sorted(zip(pipe.classes_, pr), key=lambda kv: -kv[1]))
        results.append((p, label, probs))
    return results


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--model", default=os.path.join("models", "ser_model.joblib"))
    args = ap.parse_args(argv)
    for path, label, probs in predict(args.files, args.model):
        print(f"\n{path}\n  -> {label}")
        if probs:
            for k, v in list(probs.items())[:3]:
                print(f"     {k:9s} {v:.2f}")


if __name__ == "__main__":
    main()
