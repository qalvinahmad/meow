"""Acoustic features for the in-browser model.

Plain NumPy on purpose: web/src/features.js is a line-by-line port of this file,
and tests/features.test.mjs checks that both give the same numbers.
Audio is analysed at 8 kHz because that is the dataset's native rate.
"""
import numpy as np

SAMPLE_RATE = 8000
N_FFT = 512
HOP = 128
N_MELS = 40
N_MFCC = 20
FMIN, FMAX = 100.0, 4000.0
TRIM_DB = 30.0  # frames quieter than (loudest - 30 dB) are treated as silence
N_FEATURES = 80

FREQS = np.linspace(0, SAMPLE_RATE / 2, N_FFT // 2 + 1)
WINDOW = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)


def mel_filterbank():
    to_mel = lambda f: 2595 * np.log10(1 + f / 700)
    to_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = to_hz(np.linspace(to_mel(FMIN), to_mel(FMAX), N_MELS + 2))
    bank = np.zeros((N_MELS, len(FREQS)))
    for i in range(N_MELS):
        low, mid, high = edges[i : i + 3]
        rise = (FREQS - low) / (mid - low)
        fall = (high - FREQS) / (high - mid)
        bank[i] = np.maximum(0, np.minimum(rise, fall)) * 2 / (high - low)
    return bank


def dct_matrix():
    k = np.arange(N_MFCC)[:, None]
    n = np.arange(N_MELS)[None, :]
    basis = np.cos(np.pi * k * (2 * n + 1) / (2 * N_MELS)) * np.sqrt(2 / N_MELS)
    basis[0] /= np.sqrt(2)
    return basis


MEL = mel_filterbank()
DCT = dct_matrix()


def _summary(v):
    return [v.mean(), v.std(), *np.percentile(v, [10, 50, 90])]


def extract(samples):
    """80 features from a mono 8 kHz signal. Raises ValueError if unusable."""
    x = np.asarray(samples, dtype=np.float64)
    if len(x) < N_FFT * 4:
        raise ValueError("Audio is too short: need at least 0.26 s")
    peak = np.abs(x).max()
    if peak < 1e-4:
        raise ValueError("Audio is silent")
    x = x / peak

    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]
    power = np.abs(np.fft.rfft(frames * WINDOW, axis=1)) ** 2
    level = 10 * np.log10(power.sum(1) + 1e-10)
    keep = level > level.max() - TRIM_DB
    power, level = power[keep], level[keep]
    if len(power) < 4:
        raise ValueError("Too little sound above the background level")

    mfcc = np.log(power @ MEL.T + 1e-6) @ DCT.T
    share = power / power.sum(1, keepdims=True)
    centroid = share @ FREQS
    spread = np.sqrt((share * (FREQS - centroid[:, None]) ** 2).sum(1))
    peak_hz = FREQS[2:][power[:, 2:].argmax(1)]
    flatness = np.exp(np.log(power + 1e-9).mean(1)) / power.mean(1)

    return np.concatenate([
        mfcc[:, 1:].mean(0),
        mfcc[:, 1:].std(0),
        np.diff(mfcc, axis=0).std(0),
        _summary(centroid),
        _summary(spread),
        _summary(peak_hz),
        _summary(flatness),
        [len(power) * HOP / SAMPLE_RATE, level.std()],
    ])
