"""Audio loading + feature extraction.

The SAME function is used for training and for prediction, so the two can never
drift apart (the original notebook trained on raw audio but predicted on
denoised audio).
"""
import numpy as np

SR = 22050
N_MFCC = 40
N_MELS = 64
MAX_SECONDS = 6.0


def load_audio(path, denoise=False):
    import librosa

    y, sr = librosa.load(path, sr=SR, mono=True, duration=MAX_SECONDS)
    if denoise:
        import noisereduce as nr
        y = nr.reduce_noise(y=y, sr=sr)
    y, _ = librosa.effects.trim(y, top_db=25)  # cut leading/trailing silence
    peak = np.max(np.abs(y)) if len(y) else 0.0
    if peak > 0:
        y = y / peak
    if len(y) < 2048:  # guard: too short for the STFT window
        y = np.pad(y, (0, 2048 - len(y)))
    return y, sr


def _mean_std(x):
    return [float(np.mean(x)), float(np.std(x))]


def extract_features(path, denoise=False):
    """Return a fixed-length 1-D feature vector for one audio file."""
    import librosa

    y, sr = load_audio(path, denoise=denoise)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    d_mfcc = librosa.feature.delta(mfcc)
    stft = np.abs(librosa.stft(y))
    chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
    contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS))

    scalars = []
    for feat in (
        librosa.feature.zero_crossing_rate(y),
        librosa.feature.rms(y=y),
        librosa.feature.spectral_centroid(y=y, sr=sr),
        librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85),
        librosa.feature.spectral_bandwidth(y=y, sr=sr),
    ):
        scalars += _mean_std(feat)

    return np.hstack([
        mfcc.mean(axis=1), mfcc.std(axis=1),     # 40 + 40
        d_mfcc.mean(axis=1),                     # 40
        chroma.mean(axis=1),                     # 12
        contrast.mean(axis=1),                   # 7
        mel.mean(axis=1),                        # 64
        scalars,                                 # 10
    ]).astype(np.float32)


def extract_many(paths, denoise=False, n_jobs=-1):
    """Parallel extraction. Files that fail come back as None."""
    from joblib import Parallel, delayed

    def safe(p):
        try:
            return extract_features(p, denoise=denoise)
        except Exception as exc:  # noqa: BLE001 - one bad file must not kill the run
            print(f"[skip] {p}: {exc}")
            return None

    return Parallel(n_jobs=n_jobs, verbose=5)(delayed(safe)(p) for p in paths)
