"""Score the CNN twice: with the original leaked split, and on unseen cats.

    python leakage_check.py            # about 30 minutes on a laptop CPU
"""
import argparse

import numpy as np
import tensorflow as tf
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from config import SEED
from data_processing import extract_augmented, load_dataset, warm_up
from model import create_model


def fit_predict(X_train, y_train, X_test, epochs):
    tf.keras.utils.set_random_seed(0)
    scaler = StandardScaler().fit(X_train)
    model = create_model((X_train.shape[1], 1), 3)
    model.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy")
    weights = len(y_train) / (3 * np.bincount(y_train))
    model.fit(scaler.transform(X_train)[..., None], y_train, epochs=epochs, batch_size=64,
              verbose=0, class_weight=dict(enumerate(weights)))
    return model.predict(scaler.transform(X_test)[..., None], verbose=0).argmax(1)


def report(name, y, predicted):
    print(f"{name}: accuracy {accuracy_score(y, predicted):.3f}, "
          f"balanced accuracy {balanced_accuracy_score(y, predicted):.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    epochs = parser.parse_args().epochs

    paths, labels, cats = load_dataset()
    y = LabelEncoder().fit_transform(labels)
    warm_up(paths[0])
    X = np.array(Parallel(n_jobs=-1)(delayed(extract_augmented)(p, SEED + i) for i, p in enumerate(paths)))
    clips, versions, features = X.shape

    X_all, y_all = X.reshape(-1, features), np.repeat(y, versions)
    train, test = train_test_split(np.arange(len(y_all)), test_size=0.2, random_state=SEED, stratify=y_all)
    report("Leaked split", y_all[test], fit_predict(X_all[train], y_all[train], X_all[test], epochs))

    predicted = np.zeros(clips, int)
    for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(y, y, cats):
        # Test on the original recordings only (version 0).
        predicted[test] = fit_predict(X[train].reshape(-1, features), np.repeat(y[train], versions), X[test, 0], epochs)
    report("Unseen cats", y, predicted)


if __name__ == "__main__":
    main()
