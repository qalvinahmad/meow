import joblib
import numpy as np
import tensorflow as tf
from data_processing import load_dataset, prepare_data
from model import create_model
from train import train_model
from utils import plot_training_history, plot_confusion_matrix, print_evaluation_results
from config import *

def main():
    # 1. Load dataset
    print("\n1. Loading dataset...")
    file_paths, labels = load_dataset()
    
    # Print dataset statistics
    unique_labels = set(labels)
    print(f"\nTotal files: {len(file_paths)}")
    print("Label distribution:")
    for label in unique_labels:
        count = labels.count(label)
        print(f"  - {label}: {count} files")
    
    # 2. Prepare data
    print("\n2. Preparing data...")
    X_train, X_test, y_train, y_test, scaler, label_encoder = prepare_data(file_paths, labels)
    
    # 3. Create model
    print("\n3. Creating model...")
    input_shape = (X_train.shape[1], 1)
    num_classes = len(np.unique(y_train))
    model = create_model(input_shape, num_classes)
    model.summary()
    
    # 4. Train model
    print("\n4. Training model...")
    history = train_model(model, X_train, y_train, X_test, y_test)
    
    # 5. Evaluate model
    print("\n5. Evaluating model...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)
    y_pred = np.argmax(model.predict(X_test), axis=1)
    
    # 6. Visualize results
    print("\n6. Generating visualizations...")
    plot_training_history(history)
    plot_confusion_matrix(y_test, y_pred, label_encoder.classes_)
    print_evaluation_results(history, test_acc, test_loss)
    
    # 7. Save model and preprocessors
    print("\n7. Saving model and preprocessors...")
    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)
    
    print("\nTraining completed successfully!")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Scaler saved to: {SCALER_PATH}")
    print(f"Label encoder saved to: {LABEL_ENCODER_PATH}")
    
    # 8. Print usage example
    print("""
Example usage for prediction:
```python
import tensorflow as tf
import joblib
from predict import predict_cat_mood

# Load model and preprocessors
model = tf.keras.models.load_model('cat_mood_classifier.keras')
scaler = joblib.load('feature_scaler.joblib')
label_encoder = joblib.load('label_encoder.joblib')

# Predict mood from new audio file
audio_path = 'path/to/new/cat_sound.wav'
mood, confidence = predict_cat_mood(audio_path, model, scaler, label_encoder)
print(f'Predicted mood: {mood} (confidence: {confidence:.2f}%)')
```
""")

if __name__ == "__main__":
    main()
