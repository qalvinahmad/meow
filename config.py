from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "meow" / "dataset"
MODEL_PATH = ROOT / "cat_mood_classifier.keras"
SCALER_PATH = ROOT / "feature_scaler.joblib"
LABEL_ENCODER_PATH = ROOT / "label_encoder.joblib"
REPORTS_PATH = ROOT / "reports"
WEB_PATH = ROOT / "web" / "dist"

# Audio
SAMPLE_RATE = 22050
DURATION = 3.0

# Training
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 0.0003
SEED = 42

MOODS = {
    "B": "Brushing: suara kucing saat disisir atau dirawat",
    "F": "Waiting for food: suara kucing saat menunggu makanan",
    "I": "Isolation: suara kucing saat sendirian di tempat asing",
}
