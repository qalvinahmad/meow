import numpy as np
from data_processing import extract_features

def predict_cat_mood(audio_path, model, scaler, label_encoder):
    features = extract_features(audio_path)
    features = scaler.transform(features.reshape(1, -1))
    features = features.reshape(1, features.shape[1], 1)
    
    prediction = model.predict(features)
    predicted_class = np.argmax(prediction, axis=1)[0]
    predicted_label = label_encoder.inverse_transform([predicted_class])[0]
    confidence = prediction[0][predicted_class] * 100
    
    return predicted_label, confidence
