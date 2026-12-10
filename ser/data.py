"""Dataset discovery: turn the four raw audio folders into one metadata table.

Columns: path, emotion, source, speaker
`speaker` is "<source>:<id>" and is used for speaker-independent splitting.
"""
import glob
import json
import os
import re

import pandas as pd

RAVDESS_MAP = {
    "01": "neutral", "02": "neutral",  # 02 = "calm", merged into neutral
    "03": "happy", "04": "sad", "05": "angry",
    "06": "fear", "07": "disgust", "08": "surprise",
}
SAVEE_MAP = {
    "a": "angry", "d": "disgust", "f": "fear", "h": "happy",
    "n": "neutral", "sa": "sad", "su": "surprise",
}
CREMA_MAP = {
    "ANG": "angry", "DIS": "disgust", "FEA": "fear",
    "HAP": "happy", "NEU": "neutral", "SAD": "sad",
}
TESS_MAP = {
    "angry": "angry", "disgust": "disgust", "fear": "fear",
    "happy": "happy", "neutral": "neutral", "sad": "sad",
    "ps": "surprise",  # "pleasant surprise"
}

DATASETS = ["ravdess", "tess", "savee", "crema"]
PATHS_FILE = os.path.join("data", "paths.json")


def _wavs(root):
    """Every .wav under root, searching all subfolders."""
    return glob.glob(os.path.join(root, "**", "*.wav"), recursive=True)


# RAVDESS: 03-01-05-01-02-01-12.wav -> emotion code = 3rd field, actor = last field
def parse_ravdess(root):
    for f in _wavs(root):
        parts = os.path.splitext(os.path.basename(f))[0].split("-")
        if len(parts) < 7:
            continue
        yield f, RAVDESS_MAP.get(parts[2]), "RAVDESS", f"RAVDESS:{parts[6]}"


# TESS: OAF_back_angry.wav -> emotion = last token, speaker = OAF / YAF
def parse_tess(root):
    for f in _wavs(root):
        parts = os.path.splitext(os.path.basename(f))[0].split("_")
        yield f, TESS_MAP.get(parts[-1].lower()), "TESS", f"TESS:{parts[0].upper()}"


# SAVEE: DC_a01.wav -> speaker = DC, emotion = letters of last token
def parse_savee(root):
    for f in _wavs(root):
        parts = os.path.splitext(os.path.basename(f))[0].split("_")
        if len(parts) < 2:
            continue
        token = re.sub(r"\d+", "", parts[-1]).lower()
        yield f, SAVEE_MAP.get(token), "SAVEE", f"SAVEE:{parts[0].upper()}"


# CREMA-D: 1001_DFA_ANG_XX.wav -> actor = 1st field, emotion = 3rd field
def parse_crema(root):
    for f in _wavs(root):
        parts = os.path.splitext(os.path.basename(f))[0].split("_")
        if len(parts) < 3:
            continue
        yield f, CREMA_MAP.get(parts[2]), "CREMA-D", f"CREMA-D:{parts[0]}"


PARSERS = {
    "ravdess": parse_ravdess,
    "tess": parse_tess,
    "savee": parse_savee,
    "crema": parse_crema,
}


def resolve_paths(cli_paths=None):
    """Priority: CLI flag > data/paths.json (written by download script) > data/<name>."""
    saved = {}
    if os.path.exists(PATHS_FILE):
        with open(PATHS_FILE, encoding="utf-8") as fh:
            saved = json.load(fh)
    cli_paths = cli_paths or {}
    return {
        name: cli_paths.get(name) or saved.get(name) or os.path.join("data", name)
        for name in DATASETS
    }


def build_metadata(paths, verbose=True):
    rows = []
    for name in DATASETS:
        root = paths[name]
        if not os.path.isdir(root):
            print(f"[warn] {name}: folder not found -> {root} (skipped)")
            continue
        data = list(PARSERS[name](root))
        if verbose:
            print(f"{name:8s} {len(data):6d} files")
        rows.extend(data)

    if not rows:
        raise SystemExit(
            "No audio found. Run `python scripts/download_data.py` or pass "
            "--ravdess/--tess/--savee/--crema paths."
        )

    df = pd.DataFrame(rows, columns=["path", "emotion", "source", "speaker"])
    n_before = len(df)
    df = df.dropna(subset=["emotion"]).reset_index(drop=True)
    if verbose:
        print(f"Dropped {n_before - len(df)} files with unknown emotion; kept {len(df)}")
        print("\nPer source / emotion:")
        print(df.groupby(["source", "emotion"]).size().unstack(fill_value=0))
    return df
