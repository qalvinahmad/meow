import os

# Path konfigurasi
BASE_PATH = "/Users/alvinahmad/Desktop/meow_cat_classification"
MAIN_DATASET_PATH = os.path.join(BASE_PATH, "meow/dataset")
EXTRAS_PATH = os.path.join(BASE_PATH, "meow/extras")
MODEL_PATH = os.path.join(BASE_PATH, "cat_mood_classifier.keras")
SCALER_PATH = os.path.join(BASE_PATH, "feature_scaler.joblib")
LABEL_ENCODER_PATH = os.path.join(BASE_PATH, "label_encoder.joblib")

# Parameter audio
SAMPLE_RATE = 22050
DURATION = 3.0

# Parameter model yang dioptimalkan
BATCH_SIZE = 16  # reduced batch size
EPOCHS = 300  # increased epochs
LEARNING_RATE = 0.0003  # reduced learning rate
