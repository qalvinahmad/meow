import librosa
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from config import DATASET_PATH, DURATION, SAMPLE_RATE, SEED


def augment_audio(y, sr):
    """The original signal plus 15 altered copies."""
    augmented = []
    augmented.append(y)  # original

    # Time stretching dengan lebih banyak variasi
    stretch_rates = [0.8, 0.9, 1.1, 1.2]
    for rate in stretch_rates:
        augmented.append(librosa.effects.time_stretch(y, rate=rate))

    # Pitch shifting dengan lebih banyak variasi
    pitch_shifts = [-3, -2, -1, 1, 2, 3]
    for steps in pitch_shifts:
        augmented.append(librosa.effects.pitch_shift(y=y, sr=sr, n_steps=steps))

    # Multiple noise levels
    noise_factors = [0.003, 0.005, 0.007]
    for factor in noise_factors:
        noise = np.random.normal(0, factor, len(y))
        augmented.append(y + noise)

    # Time shifting
    shift_range = int(sr * 0.5)  # shift by up to 0.5 seconds
    for _ in range(2):
        shift = np.random.randint(-shift_range, shift_range)
        augmented.append(np.roll(y, shift))

    return augmented


# These arrays are small: with many BLAS threads this runs about 6 times slower.
@threadpool_limits.wrap(limits=1)
def extract_features_from_array(y, sr):
    if len(y) == 0 or np.abs(y).max() < 1e-4:
        raise ValueError("Audio is empty or silent")
    if len(y) < DURATION * sr:
        y = np.pad(y, (0, int(DURATION * sr) - len(y)), 'constant')

    # MFCC (Mel Frequency Cepstral Coefficients)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=30)
    mfccs_mean = np.mean(mfccs, axis=1)
    mfccs_std = np.std(mfccs, axis=1)
    mfccs_delta = librosa.feature.delta(mfccs)
    mfccs_delta_mean = np.mean(mfccs_delta, axis=1)

    # Chromagram
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    # Basic audio features
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    rms = np.mean(librosa.feature.rms(y=y))
    spec_cent = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))

    # Mel spectrogram
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_spec_mean = np.mean(mel_spec, axis=1)

    # Combine all features
    features = np.concatenate([
        mfccs_mean,
        mfccs_std,
        mfccs_delta_mean,
        chroma_mean,
        [zcr, rms, spec_cent],
        mel_spec_mean
    ])

    if not np.all(np.isfinite(features)):
        raise ValueError("Audio produced invalid features")
    return features


def extract_features(audio_path, duration=DURATION):
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=duration)
    return extract_features_from_array(y, sr)


def load_dataset():
    """Return paths, context labels (B/F/I) and cat IDs, all read from the filenames.

    meow/extras is left out: it holds non-meow sounds and whole sequences of the same cats.
    """
    paths = sorted(DATASET_PATH.glob("*.wav"))
    if not paths:
        raise FileNotFoundError(f"No .wav files in {DATASET_PATH}")
    parts = [p.stem.split("_") for p in paths]
    return paths, np.array([p[0] for p in parts]), np.array([p[1] for p in parts])


def split_by_cat(labels, cats):
    """Train/validation/test indices (about 60/20/20) with no cat in two sets.

    Splitting has to happen before augmentation. Otherwise altered copies of one
    recording land on both sides and the score measures memory, not understanding.
    """
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(labels, labels, cats)
    parts = [test for _, test in folds]
    return np.concatenate(parts[2:]), parts[1], parts[0]


def extract_augmented(path, seed):
    """Features for every augmented version of one clip."""
    np.random.seed(seed)
    y, sr = librosa.load(path, sr=SAMPLE_RATE, duration=DURATION)
    return [extract_features_from_array(version, sr) for version in augment_audio(y, sr)]


def warm_up(path):
    """Compile librosa's numba code once, before any worker starts.

    Workers that compile at the same time corrupt the shared cache, and every later
    run then crashes with a segmentation fault.
    """
    extract_augmented(path, SEED)


def prepare_data(paths, labels, cats):
    train, val, test = split_by_cat(labels, cats)
    encoder = LabelEncoder().fit(labels)

    warm_up(paths[0])
    with Parallel(n_jobs=-1) as parallel:
        print(f"Training: {len(train)} clips, augmented")
        augmented = parallel(delayed(extract_augmented)(paths[i], SEED + i) for i in train)
        print(f"Validation: {len(val)} clips. Test: {len(test)} clips")
        X_val = np.array(parallel(delayed(extract_features)(paths[i]) for i in val))
        X_test = np.array(parallel(delayed(extract_features)(paths[i]) for i in test))
    X_train = np.array([features for clip in augmented for features in clip])
    y_train = np.repeat(labels[train], [len(clip) for clip in augmented])

    scaler = StandardScaler().fit(X_train)
    as_input = lambda X: scaler.transform(X)[..., np.newaxis]
    return {
        "train": (as_input(X_train), encoder.transform(y_train)),
        "val": (as_input(X_val), encoder.transform(labels[val])),
        "test": (as_input(X_test), encoder.transform(labels[test])),
        "scaler": scaler,
        "label_encoder": encoder,
    }
