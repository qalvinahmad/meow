import os
import numpy as np
import librosa
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from config import *
from tqdm import tqdm  # Import tqdm untuk progress bar

def augment_audio(y, sr):
    augmented = []
    augmented.append(y)  # original
    
    # Time stretching dengan lebih banyak variasi
    stretch_rates = [0.8, 0.9, 1.1, 1.2]
    for rate in stretch_rates:
        augmented.append(librosa.effects.time_stretch(y, rate=rate))
    
    # Pitch shifting dengan lebih banyak variasi
    pitch_shifts = [-3, -2, -1, 1, 2, 3]
    for steps in pitch_shifts:
        augmented.append(librosa.effects.pitch_shift(y=y, sr=sr, n_steps=steps))
    
    # Multiple noise levels
    noise_factors = [0.003, 0.005, 0.007]
    for factor in noise_factors:
        noise = np.random.normal(0, factor, len(y))
        augmented.append(y + noise)
    
    # Time shifting
    shift_range = int(sr * 0.5)  # shift by up to 0.5 seconds
    for _ in range(2):
        shift = np.random.randint(-shift_range, shift_range)
        augmented.append(np.roll(y, shift))
    
    return augmented

def extract_features_from_array(y, sr):
    try:
        if len(y) < DURATION * sr:
            y = np.pad(y, (0, int(DURATION * sr) - len(y)), 'constant')
        
        # MFCC (Mel Frequency Cepstral Coefficients)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=30)
        mfccs_mean = np.mean(mfccs, axis=1)
        mfccs_std = np.std(mfccs, axis=1)
        mfccs_delta = librosa.feature.delta(mfccs)
        mfccs_delta_mean = np.mean(mfccs_delta, axis=1)
        
        # Chromagram
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)
        
        # Basic audio features
        zcr = np.mean(librosa.feature.zero_crossing_rate(y))
        rms = np.mean(librosa.feature.rms(y=y))
        spec_cent = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        
        # Mel spectrogram
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_spec_mean = np.mean(mel_spec, axis=1)
        
        # Combine all features
        features = np.concatenate([
            mfccs_mean, 
            mfccs_std,
            mfccs_delta_mean,
            chroma_mean,
            [zcr, rms, spec_cent],
            mel_spec_mean
        ])
        
        # Check for NaN or infinite values
        if np.any(np.isnan(features)) or np.any(np.isinf(features)):
            print(f"Warning: Found NaN or Inf in features, replacing with zeros")
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        
        return features
        
    except Exception as e:
        print(f"Error in extract_features_from_array: {str(e)}")
        return np.zeros(30*2 + 30 + 12 + 3 + 128)  # Adjusted size based on features

def extract_features(audio_path, duration=DURATION):
    try:
        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=duration)
        return extract_features_from_array(y, sr)
    except Exception as e:
        print(f"Error processing {audio_path}: {str(e)}")
        return np.zeros(30*2 + 30 + 12 + 3 + 128)  # Same size as above

def load_dataset():
    file_paths = []
    labels = []
    
    # Load main dataset
    print("Loading main dataset...")
    for filename in os.listdir(MAIN_DATASET_PATH):
        if filename.endswith(".wav"):
            file_paths.append(os.path.join(MAIN_DATASET_PATH, filename))
            labels.append(filename.split("_")[0])

    # Load extras if exists
    if os.path.exists(EXTRAS_PATH):
        print("Loading extra dataset...")
        for filename in os.listdir(EXTRAS_PATH):
            if filename.endswith(".wav"):
                file_paths.append(os.path.join(EXTRAS_PATH, filename))
                labels.append(filename.split("_")[0])

    return file_paths, labels

def prepare_data(file_paths, labels):
    print("Extracting features and augmenting data...")
    features = []
    augmented_labels = []
    
    # Use tqdm for progress bar
    for path, label in tqdm(zip(file_paths, labels), total=len(file_paths), desc="Processing files"):
        try:
            # Original features
            orig_features = extract_features(path)
            if orig_features is not None:
                features.append(orig_features)
                augmented_labels.append(label)
            
            # Load audio for augmentation
            y, sr = librosa.load(path, sr=SAMPLE_RATE, duration=DURATION)
            
            # Apply augmentation
            augmented_audio = augment_audio(y, sr)
            for aug_audio in augmented_audio[1:]:  # Skip original
                aug_features = extract_features_from_array(aug_audio, sr)
                if aug_features is not None:
                    features.append(aug_features)
                    augmented_labels.append(label)
                    
        except Exception as e:
            print(f"\nError processing {path}: {str(e)}")
            continue
    
    if not features:
        raise ValueError("No features were successfully extracted!")
    
    print(f"\nTotal samples after augmentation: {len(features)}")
    
    X = np.array(features)
    print(f"Feature array shape: {X.shape}")
    
    # Encode labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(augmented_labels)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Reshape for CNN
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test, scaler, label_encoder
