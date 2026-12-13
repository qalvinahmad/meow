import os
import librosa
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
import pandas as pd
from sklearn.utils import class_weight
from tensorflow.keras.layers import Conv1D, BatchNormalization, MaxPooling1D, Dropout, Flatten, Dense, GaussianNoise
from scipy.signal import resample

def augment_audio(y, sr):
    augmented = []
    # Original
    augmented.append(y)
    
    # Time stretching
    stretch_rates = [0.8, 1.2]
    for rate in stretch_rates:
        augmented.append(librosa.effects.time_stretch(y, rate=rate))
    
    # Pitch shifting
    pitch_shifts = [-2, 2]
    for steps in pitch_shifts:
        augmented.append(librosa.effects.pitch_shift(y=y, sr=sr, n_steps=steps))
    
    # Add noise
    noise_factor = 0.005
    noise = np.random.normal(0, noise_factor, len(y))
    augmented.append(y + noise)
    
    return augmented

# Fungsi untuk memuat file audio dan mengekstrak fitur yang lebih komprehensif
def extract_features(audio_path, duration=3.0):
    # Memuat audio dengan durasi tetap untuk konsistensi
    try:
        y, sr = librosa.load(audio_path, sr=22050, duration=duration)
        
        # Pastikan panjang audio konsisten
        if len(y) < duration * sr:
            y = np.pad(y, (0, int(duration * sr) - len(y)), 'constant')
            
        # Ekstrak berbagai fitur audio
        # MFCC dengan lebih banyak koefisien
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=30)
        
        # Statistik dari MFCC (mean, std, min, max)
        mfccs_mean = np.mean(mfccs, axis=1)
        mfccs_std = np.std(mfccs, axis=1)
        mfccs_delta = librosa.feature.delta(mfccs)
        mfccs_delta_mean = np.mean(mfccs_delta, axis=1)
        
        # Fitur-fitur tambahan
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)
        
        # Spectral contrast
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        contrast_mean = np.mean(contrast, axis=1)
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(y)
        zcr_mean = np.mean(zcr)
        
        # RMS energy
        rms = librosa.feature.rms(y=y)
        rms_mean = np.mean(rms)
        
        # Spectral rolloff
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        rolloff_mean = np.mean(rolloff)
        
        # Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        
        # Temporal features
        zero_crossing_rate = librosa.feature.zero_crossing_rate(y)[0]
        rms = librosa.feature.rms(y=y)[0]
        
        # Mel spectrogram
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_spec_mean = np.mean(mel_spec, axis=1)
        
        # Gabungkan semua fitur
        features = np.hstack((
            mfccs_mean, mfccs_std, chroma_mean, contrast_mean, 
            np.array([zcr_mean, rms_mean, rolloff_mean]),
            mfccs_delta_mean,
            np.mean(spectral_centroids), np.std(spectral_centroids),
            np.mean(spectral_rolloff), np.std(spectral_rolloff),
            np.mean(spectral_bandwidth), np.std(spectral_bandwidth),
            np.mean(zero_crossing_rate), np.std(zero_crossing_rate),
            np.mean(rms), np.std(rms),
            mel_spec_mean
        ))
        
        return features
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        # Return zeros array dengan ukuran yang sama
        return np.zeros(30*3 + 8 + 128)  # Sesuaikan dengan jumlah fitur

# Definisikan folder dataset
main_dataset_path = "/Users/alvinahmad/Desktop/meow_cat_classification/meow/dataset"
extras_path = "/Users/alvinahmad/Desktop/meow_cat_classification/meow/extras"

# Membaca semua file .wav
file_paths = []
labels = []

# Membaca file dari dataset utama
print("Memuat dataset utama...")
main_dataset_count = 0
for filename in os.listdir(main_dataset_path):
    if filename.endswith(".wav"):
        file_path = os.path.join(main_dataset_path, filename)
        file_paths.append(file_path)
        
        # Ekstrak label dari nama file
        label = filename.split("_")[0]
        labels.append(label)
        main_dataset_count += 1

# Membaca file dari folder extras (jika ada)
extras_count = 0
if os.path.exists(extras_path):
    print("Memuat dataset tambahan...")
    for filename in os.listdir(extras_path):
        if filename.endswith(".wav"):
            file_path = os.path.join(extras_path, filename)
            file_paths.append(file_path)
            
            # Tentukan label sesuai kebutuhan
            label = filename.split("_")[0]  # Sesuaikan dengan format penamaan
            labels.append(label)
            extras_count += 1

# Menampilkan statistik dataset
print(f"Total file data: {main_dataset_count + extras_count}")
print(f"Jumlah file di dataset utama: {main_dataset_count}")
print(f"Jumlah file di folder extras: {extras_count}")

# Menyandikan label menjadi angka
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(labels)

# Menghitung dan menampilkan distribusi kelas
num_classes = len(np.unique(encoded_labels))
class_counts = np.bincount(encoded_labels)
class_names = label_encoder.classes_

print(f"Jumlah kelas dalam dataset: {num_classes}")
print("Distribusi kelas:")
for i, name in enumerate(class_names):
    print(f"  - {name}: {class_counts[i]} samples")

# Ekstraksi fitur untuk setiap file audio dengan progress
print("\nMengekstrak fitur audio...")
features = []
for i, path in enumerate(file_paths):
    if i % 50 == 0:
        print(f"  - Memproses file {i+1}/{len(file_paths)}")
    features.append(extract_features(path))

# Mengonversi ke numpy array
X = np.array(features)
y = np.array(encoded_labels)

# Deteksi dan tangani nilai NaN
if np.isnan(X).any():
    print("Warning: Terdapat nilai NaN dalam fitur, mengganti dengan 0")
    X = np.nan_to_num(X)

# Normalisasi fitur (penting untuk performa model)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Membagi dataset dengan stratifikasi untuk menjaga distribusi kelas
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Reshape data untuk CNN
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

print(f"Bentuk data training: {X_train.shape}")
print(f"Bentuk data testing: {X_test.shape}")

# Define input shape BEFORE model creation
input_shape = (X_train.shape[1], 1)
print(f"Input shape: {input_shape}")

# Hitung class weights untuk menangani ketidakseimbangan kelas
class_weights = class_weight.compute_class_weight(
    'balanced', classes=np.unique(y_train), y=y_train
)
class_weights_dict = {i: weight for i, weight in enumerate(class_weights)}

# Create the model
print("\nMembangun model...")
model = models.Sequential()

# Input layer
model.add(layers.Input(shape=input_shape))

# First Conv block
model.add(Conv1D(32, 3, activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(MaxPooling1D(2))
model.add(Dropout(0.2))

# Second Conv block
model.add(Conv1D(64, 3, activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(MaxPooling1D(2))
model.add(Dropout(0.3))

# Dense layers
model.add(Flatten())
model.add(Dense(64, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.5))
model.add(Dense(num_classes, activation='softmax'))

# Show model summary
model.summary()

# Kompilasi model dengan optimizer yang lebih sederhana
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
model.compile(
    optimizer=optimizer,
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Callbacks yang lebih agresif
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=25,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_accuracy',
        factor=0.2,
        patience=10,
        min_lr=0.00001,
        verbose=1
    ),
    tf.keras.callbacks.ModelCheckpoint(
        'best_cat_mood_model.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# Training dengan parameter yang lebih sesuai
history = model.fit(
    X_train, y_train,
    epochs=200,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=callbacks,
    class_weight=class_weights_dict,
    verbose=1
)

# Menampilkan grafik accuracy dan loss
plt.figure(figsize=(12, 5))

# Plot accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Plot loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig('training_performance.png')
plt.show()

# Evaluasi model pada data uji
print("\nEvaluasi model:")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)

# Prediksi pada data uji
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)

# Confusion matrix dan classification report
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# Membuat classification report
cr = classification_report(y_test, y_pred_classes, target_names=class_names)
print("\nClassification Report:")
print(cr)

# Membuat confusion matrix
cm = confusion_matrix(y_test, y_pred_classes)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png')
plt.show()

# Menyimpan model
print("\nMenyimpan model...")
model.save("cat_mood_classifier.keras")

# Menyimpan scaler untuk preprocessing data baru
import joblib
joblib.dump(scaler, 'feature_scaler.joblib')

# Menyimpan label encoder
joblib.dump(label_encoder, 'label_encoder.joblib')

# Fungsi untuk inferensi pada file audio baru
def predict_cat_mood(audio_path, model, scaler, label_encoder):
    # Ekstrak fitur
    features = extract_features(audio_path)
    features = scaler.transform(features.reshape(1, -1))
    features = features.reshape(1, features.shape[1], 1)
    
    # Prediksi
    prediction = model.predict(features)
    predicted_class = np.argmax(prediction, axis=1)[0]
    predicted_label = label_encoder.inverse_transform([predicted_class])[0]
    confidence = prediction[0][predicted_class] * 100
    
    return predicted_label, confidence

print("\nHasil Pelatihan:")
print(f"Training Accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Loss: {test_loss:.4f}")

# Contoh penggunaan fungsi prediksi
print("\nContoh cara menggunakan model untuk prediksi:")
print("""
# Memuat model dan preprocessor
model = tf.keras.models.load_model('cat_mood_classifier.keras')
scaler = joblib.load('feature_scaler.joblib')
label_encoder = joblib.load('label_encoder.joblib')

# Prediksi mood kucing dari file audio
audio_path = 'path/to/new/cat_sound.wav'
mood, confidence = predict_cat_mood(audio_path, model, scaler, label_encoder)
print(f'Kucing sepertinya sedang {mood} (confidence: {confidence:.2f}%)')
""")