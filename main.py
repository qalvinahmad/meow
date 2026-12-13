"""Train the Keras model and report how it does on cats it has never heard.

    python main.py            # writes cat_mood_classifier.keras and reports/
"""
import argparse

import joblib
import numpy as np
from sklearn.metrics import classification_report

from config import EPOCHS, LABEL_ENCODER_PATH, MODEL_PATH, REPORTS_PATH, SCALER_PATH
from data_processing import load_dataset, prepare_data
from model import create_model
from train import train_model
from utils import plot_confusion_matrix, plot_training_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--no-save", action="store_true", help="evaluate only, keep the current model")
    args = parser.parse_args()

    paths, labels, cats = load_dataset()
    print(f"{len(paths)} clips from {len(set(cats))} cats")
    data = prepare_data(paths, labels, cats)
    names = list(data["label_encoder"].classes_)

    X_train, _ = data["train"]
    model = create_model((X_train.shape[1], 1), len(names))
    history = train_model(model, data["train"], data["val"], args.epochs)

    X_test, y_test = data["test"]
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print("\nTest set: cats the model has never heard")
    print(classification_report(y_test, y_pred, target_names=names, zero_division=0))

    REPORTS_PATH.mkdir(exist_ok=True)
    plot_training_history(history, REPORTS_PATH / "training_performance.png")
    plot_confusion_matrix(y_test, y_pred, names, REPORTS_PATH / "confusion_matrix.png")

    if not args.no_save:
        model.save(MODEL_PATH)
        joblib.dump(data["scaler"], SCALER_PATH)
        joblib.dump(data["label_encoder"], LABEL_ENCODER_PATH)
        print(f"Saved {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
