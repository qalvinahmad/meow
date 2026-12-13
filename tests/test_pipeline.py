import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from browser_model.features import N_FEATURES, extract
from data_processing import extract_features, load_dataset, split_by_cat

SAMPLES = sorted((ROOT / "web" / "public" / "samples").glob("*.wav"))


def test_no_cat_is_in_two_splits():
    _, labels, cats = load_dataset()
    train, val, test = split_by_cat(labels, cats)
    groups = [set(cats[part]) for part in (train, val, test)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert sorted(np.concatenate([train, val, test])) == list(range(len(labels)))
    for part in (train, val, test):
        assert set(labels[part]) == {"B", "F", "I"}


def test_silence_is_an_error_not_a_prediction(tmp_path):
    silent = tmp_path / "silent.wav"
    sf.write(silent, np.zeros(22050), 22050)
    with pytest.raises(ValueError):
        extract_features(silent)
    with pytest.raises(ValueError):
        extract(np.zeros(8000))


def test_browser_features_ignore_volume():
    audio, _ = sf.read(SAMPLES[0])
    loud, quiet = extract(audio), extract(audio * 0.2)
    assert loud.shape == (N_FEATURES,)
    np.testing.assert_allclose(loud, quiet, rtol=1e-6)
