import joblib
import numpy as np
import tensorflow as tf

from config import LABEL_ENCODER_PATH, MODEL_PATH, MOODS, SCALER_PATH
from data_processing import extract_features


class CatMoodPredictor:
    def __init__(self):
        self.model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        self.scaler = joblib.load(SCALER_PATH)
        self.classes = [str(c) for c in joblib.load(LABEL_ENCODER_PATH).classes_]

    def predict(self, audio_path):
        features = self.scaler.transform(extract_features(audio_path).reshape(1, -1))
        scores = self.model.predict(features[..., np.newaxis], verbose=0)[0]
        mood = self.classes[int(np.argmax(scores))]
        return {
            "mood": mood,
            "description": MOODS[mood],
            "confidence": round(float(scores.max()) * 100, 2),
            "scores": {c: round(float(s), 4) for c, s in zip(self.classes, scores)},
        }
