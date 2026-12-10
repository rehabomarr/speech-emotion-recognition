"""Train + compare classifiers, evaluate on a held-out test set, save the best.

    python -m ser.train                      # speaker-independent split (honest)
    python -m ser.train --split random      # random split (optimistic, for comparison)
    python -m ser.train --denoise           # enable noisereduce (slow)
"""
import argparse
import json
import os
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ser.data import build_metadata, resolve_paths
from ser.features import extract_many

SEED = 42


def get_models():
    return {
        "Naive Bayes": GaussianNB(),
        "Logistic Regression": LogisticRegression(max_iter=2000, C=1.0),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "SVM (RBF)": SVC(kernel="rbf", C=10, gamma="scale", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
        "Bagging (Trees)": BaggingClassifier(DecisionTreeClassifier(), n_estimators=100,
                                             n_jobs=-1, random_state=SEED),
        "MLP": MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=400,
                             early_stopping=True, random_state=SEED),
    }


def load_or_extract(df, denoise, cache_dir):
    """Feature extraction is the slow step (~12k files), so cache it."""
    os.makedirs(cache_dir, exist_ok=True)
    tag = "denoised" if denoise else "raw"
    cache = os.path.join(cache_dir, f"features_{tag}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        cached = dict(zip(z["paths"], z["X"]))
        if all(p in cached for p in df["path"]):
            print(f"Loaded cached features: {cache}")
            return df, np.stack([cached[p] for p in df["path"]])

    print(f"Extracting features from {len(df)} files (this takes a while)...")
    t0 = time.time()
    feats = extract_many(df["path"].tolist(), denoise=denoise)
    ok = [i for i, f in enumerate(feats) if f is not None]
    df = df.iloc[ok].reset_index(drop=True)
    X = np.stack([feats[i] for i in ok])
    np.savez_compressed(cache, paths=df["path"].values, X=X)
    print(f"Done in {time.time() - t0:.0f}s -> {X.shape}")
    return df, X


def make_split(df, split):
    """Return train / val / test index arrays."""
    y = df["emotion"].values
    idx = np.arange(len(df))
    if split == "random":
        tv, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
        tr, va = train_test_split(tv, test_size=0.2, stratify=y[tv], random_state=SEED)
        return tr, va, te

    # speaker-independent: no actor appears in more than one of train/val/test
    groups = df["speaker"].values
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    tv, te = next(outer.split(idx, y, groups))
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    tr_rel, va_rel = next(inner.split(tv, y[tv], groups[tv]))
    return tv[tr_rel], tv[va_rel], te


def plot_confusion(y_true, y_pred, labels, path, title):
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_eda(df, out_dir):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.countplot(data=df, x="emotion", order=df["emotion"].value_counts().index, ax=ax[0])
    ax[0].set_title("Emotion distribution")
    ax[0].tick_params(axis="x", rotation=45)
    sns.countplot(data=df, x="source", ax=ax[1])
    ax[1].set_title("Samples per dataset")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "data_distribution.png"), dpi=150)
    plt.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", choices=["speaker", "random"], default="speaker")
    ap.add_argument("--denoise", action="store_true", help="apply noisereduce (slow)")
    ap.add_argument("--limit", type=int, default=0, help="use a random subset (quick test)")
    ap.add_argument("--out-model", default=os.path.join("models", "ser_model.joblib"))
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--cache", default="cache")
    for name in ("ravdess", "tess", "savee", "crema"):
        ap.add_argument(f"--{name}", help=f"path to the {name.upper()} folder")
    args = ap.parse_args(argv)

    os.makedirs(args.reports, exist_ok=True)
    os.makedirs(os.path.dirname(args.out_model) or ".", exist_ok=True)

    paths = resolve_paths({n: getattr(args, n) for n in ("ravdess", "tess", "savee", "crema")})
    df = build_metadata(paths)
    if args.limit:
        df = df.sample(args.limit, random_state=SEED).reset_index(drop=True)
    df.drop(columns="path").to_csv(os.path.join(args.reports, "metadata_summary.csv"), index=False)
    plot_eda(df, args.reports)

    df, X = load_or_extract(df, args.denoise, args.cache)
    y = df["emotion"].values
    labels = sorted(df["emotion"].unique())

    tr, va, te = make_split(df, args.split)
    print(f"\nSplit ({args.split}): train={len(tr)}  val={len(va)}  test={len(te)}")
    if args.split == "speaker":
        for name, ix in (("train", tr), ("val", va), ("test", te)):
            print(f"  {name:5s} speakers: {df['speaker'].iloc[ix].nunique()}")

    # --- compare models; choose by VALIDATION macro-F1 (test set stays untouched) ---
    rows = []
    fitted = {}
    for name, clf in get_models().items():
        t0 = time.time()
        pipe = make_pipeline(StandardScaler(), clf)
        pipe.fit(X[tr], y[tr])
        pred = pipe.predict(X[va])
        rows.append({
            "model": name,
            "val_accuracy": accuracy_score(y[va], pred),
            "val_macro_f1": f1_score(y[va], pred, average="macro"),
            "fit_seconds": round(time.time() - t0, 1),
        })
        fitted[name] = pipe
        print(f"{name:20s} val acc={rows[-1]['val_accuracy']:.3f}  "
              f"macro-F1={rows[-1]['val_macro_f1']:.3f}  ({rows[-1]['fit_seconds']}s)")

    res = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    res.to_csv(os.path.join(args.reports, "model_comparison.csv"), index=False)
    best_name = res.loc[0, "model"]
    print(f"\nBest on validation: {best_name}")

    plt.figure(figsize=(9, 4.5))
    sns.barplot(data=res, x="model", y="val_macro_f1", color="#4C72B0")
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Validation macro-F1")
    plt.title("Model comparison")
    plt.tight_layout()
    plt.savefig(os.path.join(args.reports, "model_comparison.png"), dpi=150)
    plt.close()

    # --- refit best on train+val, evaluate ONCE on test ---
    trva = np.concatenate([tr, va])
    final = make_pipeline(StandardScaler(), get_models()[best_name])
    final.fit(X[trva], y[trva])
    pred = final.predict(X[te])

    acc = accuracy_score(y[te], pred)
    f1m = f1_score(y[te], pred, average="macro")
    report = classification_report(y[te], pred, zero_division=0)
    print(f"\nTEST  accuracy={acc:.3f}  macro-F1={f1m:.3f}\n{report}")

    with open(os.path.join(args.reports, "classification_report.txt"), "w") as fh:
        fh.write(f"Model: {best_name}\nSplit: {args.split}\n\n{report}")
    with open(os.path.join(args.reports, "metrics.json"), "w") as fh:
        json.dump({"best_model": best_name, "split": args.split, "denoise": args.denoise,
                   "n_train": int(len(trva)), "n_test": int(len(te)),
                   "test_accuracy": acc, "test_macro_f1": f1m}, fh, indent=2)
    plot_confusion(y[te], pred, labels,
                   os.path.join(args.reports, "confusion_matrix.png"),
                   f"{best_name} - test set ({args.split} split)")

    joblib.dump({"pipeline": final, "labels": labels, "denoise": args.denoise,
                 "model_name": best_name}, args.out_model)
    print(f"\nSaved model -> {args.out_model}")


if __name__ == "__main__":
    main()
