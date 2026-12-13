import tensorflow as tf
import joblib
from predict import predict_cat_mood

class CatMoodPredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self._load_resources()

    def _load_resources(self):
        """Load model and preprocessors"""
        try:
            print("Loading model and preprocessors...")
            self.model = tf.keras.models.load_model('cat_mood_classifier.keras')
            self.scaler = joblib.load('feature_scaler.joblib')
            self.label_encoder = joblib.load('label_encoder.joblib')
        except Exception as e:
            print(f"Error loading resources: {str(e)}")
            raise

    def predict_audio(self, audio_path):
        """
        Predict cat mood from audio file
        Returns: dict containing prediction results
        """
        try:
            mood, confidence = predict_cat_mood(
                audio_path, 
                self.model, 
                self.scaler, 
                self.label_encoder
            )
            
            return {
                "status": "success",
                "prediction": {
                    "mood": mood,
                    "confidence": round(confidence, 2),
                    "possible_moods": self.label_encoder.classes_.tolist()
                }
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": str(e)
            }

# Example usage
if __name__ == "__main__":
    predictor = CatMoodPredictor()
    result = predictor.predict_audio('test_audio.wav')
    print(result)
