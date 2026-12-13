"""Train, evaluate and export the model that runs inside the landing page.

    python -m browser_model.train

Writes web/public/model/model.json, web/public/model/metrics.json, web/public/samples/*.wav and
tests/fixtures/parity.json.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from browser_model.features import MEL, DCT, SAMPLE_RATE, extract

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "meow" / "dataset"
CLASSES = ["B", "F", "I"]
PAIRS = [(0, 1), (0, 2), (1, 2)]
C, GAMMA = 3.0, 0.005
DEMO_SEED = 7  # demo clips are drawn at random, not picked by how well they score


def load():
    files = sorted(DATASET.glob("*.wav"))
    if not files:
        raise SystemExit(f"No .wav files in {DATASET}. See README, section Dataset.")
    X, y, cats = [], [], []
    for f in files:
        audio, sr = sf.read(f)
        assert sr == SAMPLE_RATE and audio.ndim == 1, f
        X.append(extract(audio))
        parts = f.stem.split("_")
        y.append(CLASSES.index(parts[0]))
        cats.append(parts[1])
    return files, np.array(X), np.array(y), np.array(cats)


class Model:
    """Scaler, RBF SVM, then a softmax calibrated on clips the SVM had not heard.

    The confidence therefore holds for cats in the training set. For a new cat it is
    too optimistic; compare the two sections of metrics.json."""

    def fit(self, X, y):
        self.svm_parts = self._fit_svm(X, y)
        scores = np.zeros((len(y), 3))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            scores[te] = self._scores(self._fit_svm(X[tr], y[tr]), X[te])
        self.calibrator = LogisticRegression(C=1.0, class_weight="balanced").fit(scores, y)
        return self

    @staticmethod
    def _fit_svm(X, y):
        scaler = StandardScaler().fit(X)
        svm = SVC(C=C, gamma=GAMMA, class_weight="balanced", decision_function_shape="ovo")
        return scaler, svm.fit(scaler.transform(X), y)

    @staticmethod
    def _scores(parts, X):
        scaler, svm = parts
        return svm.decision_function(scaler.transform(X))

    def predict_proba(self, X):
        return self.calibrator.predict_proba(self._scores(self.svm_parts, X))

    def export(self):
        scaler, svm = self.svm_parts
        # One coefficient row per class pair, so the browser needs a single dot product.
        ends = np.cumsum(svm.n_support_)
        starts = ends - svm.n_support_
        coef = np.zeros((3, len(svm.support_)))
        for row, (i, j) in enumerate(PAIRS):
            coef[row, starts[i]:ends[i]] = svm.dual_coef_[j - 1, starts[i]:ends[i]]
            coef[row, starts[j]:ends[j]] = svm.dual_coef_[i, starts[j]:ends[j]]
        r = lambda a, d=5: np.round(a, d).tolist()
        return {
            "classes": CLASSES, "gamma": GAMMA,
            "mean": r(scaler.mean_, 7), "scale": r(scaler.scale_, 7),
            "supportVectors": r(svm.support_vectors_, 4), "coef": r(coef),
            "intercept": r(svm.intercept_),
            "calibration": {"coef": r(self.calibrator.coef_), "intercept": r(self.calibrator.intercept_)},
            "mel": [[int(np.flatnonzero(m)[0]), r(m[m > 0], 8)] for m in MEL],
            "dct": r(DCT, 8),
        }


def cross_validate(X, y, cats, by_cat, repeats=5):
    runs, cm = [], np.zeros((3, 3))
    for seed in range(repeats):
        pred = np.zeros(len(y), int)
        if by_cat:
            splits = StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, cats)
        else:
            splits = StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)
        for tr, te in splits:
            pred[te] = Model().fit(X[tr], y[tr]).predict_proba(X[te]).argmax(1)
        runs.append([accuracy_score(y, pred), balanced_accuracy_score(y, pred)])
        cm += confusion_matrix(y, pred)
    mean, std = np.mean(runs, 0), np.std(runs, 0)
    return {
        "accuracy": round(mean[0], 3), "accuracy_std": round(std[0], 3),
        "balanced_accuracy": round(mean[1], 3), "balanced_accuracy_std": round(std[1], 3),
        "confusion_mean": np.round(cm / repeats, 1).tolist(),
    }


def main():
    files, X, y, cats = load()
    metrics = {
        "clips": len(y), "cats": len(set(cats)),
        "majority_class_accuracy": round(np.bincount(y).max() / len(y), 3),
        "known_cats_new_clips": cross_validate(X, y, cats, by_cat=False),
        "unseen_cats": cross_validate(X, y, cats, by_cat=True),
    }
    print(json.dumps(metrics, indent=2))

    rng = np.random.default_rng(DEMO_SEED)
    demo = np.concatenate([rng.choice(np.flatnonzero(y == c), 2, replace=False) for c in range(3)])
    train = np.setdiff1d(np.arange(len(y)), demo)
    model = Model().fit(X[train], y[train])
    proba = model.predict_proba(X)

    samples_dir, model_dir = ROOT / "web" / "public" / "samples", ROOT / "web" / "public" / "model"
    fixtures = ROOT / "tests" / "fixtures"
    for d in (samples_dir, model_dir, fixtures):
        d.mkdir(parents=True, exist_ok=True)
    for old in samples_dir.glob("*.wav"):
        old.unlink()
    samples, parity = [], []
    for i in demo:
        shutil.copy(files[i], samples_dir / files[i].name)
        _, cat, breed, sex, *_ = files[i].stem.split("_")
        samples.append({"file": files[i].name, "label": CLASSES[y[i]], "cat": cat[:3], "breed": breed, "sex": sex})
        parity.append({"file": files[i].name, "features": X[i].tolist(), "proba": proba[i].tolist()})
        print(files[i].name, "true", CLASSES[y[i]], "pred", CLASSES[proba[i].argmax()], proba[i].round(2))

    (model_dir / "model.json").write_text(json.dumps(model.export(), separators=(",", ":")))
    (model_dir / "metrics.json").write_text(json.dumps({**metrics, "samples": samples}, indent=2) + "\n")
    (fixtures / "parity.json").write_text(json.dumps(parity))


if __name__ == "__main__":
    main()
