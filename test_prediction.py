import tensorflow as tf
import joblib
from predict import predict_cat_mood
import sys

def get_mood_description(mood):
    """Return detailed description for each mood class"""
    mood_descriptions = {
        'B': "Brushing - Suara kucing saat sedang disisir/dirawat",
        'F': "Food Waiting - Suara kucing saat menunggu makanan",
        'I': "Isolation - Suara kucing saat dalam lingkungan asing/terisolasi",
    }
    return mood_descriptions.get(mood, "Unknown mood class")

def test_single_audio(audio_path=None):
    # Load model dan preprocessors
    print("\n=== Cat Mood Prediction System ===")
    print("\nLoading model and preprocessors...")
    try:
        model = tf.keras.models.load_model('cat_mood_classifier.keras')
        scaler = joblib.load('feature_scaler.joblib')
        label_encoder = joblib.load('label_encoder.joblib')
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return

    # Get audio path from command line or use default
    if not audio_path:
        audio_path = input("\nEnter the path to your audio file: ").strip()
        if not audio_path:
            print("No audio path provided. Using default 'test_audio.wav'")
            audio_path = 'test_audio.wav'
    
    print(f"\nAnalyzing audio file: {audio_path}")
    print("=" * 40)
    
    try:
        # Predict mood
        mood, confidence = predict_cat_mood(audio_path, model, scaler, label_encoder)
        
        # Display results with formatting and detailed explanation
        print("\n🎯 PREDICTION RESULTS:")
        print("=" * 60)
        print(f"🐱 Detected Mood: {mood}")
        print(f"📝 Description : {get_mood_description(mood)}")
        print(f"📊 Confidence  : {confidence:.2f}%")
        
        # Show all possible moods with descriptions
        print("\n📋 Available Mood Classes:")
        print("=" * 60)
        for mood_class in ['B', 'F', 'I']:
            print(f"   {mood_class}: {get_mood_description(mood_class)}")
            
    except FileNotFoundError:
        print(f"❌ Error: Audio file '{audio_path}' not found!")
    except Exception as e:
        print(f"❌ Error during prediction: {str(e)}")
    
    print("\n" + "=" * 60)
    print("""
Tips Interpretasi:
- Jika hasil 'B' (Brushing): Kucing mungkin merasa nyaman/senang
- Jika hasil 'F' (Food Waiting): Kucing mungkin dalam keadaan menuntut/meminta
- Jika hasil 'I' (Isolation): Kucing mungkin merasa stres/cemas
    """)

if __name__ == "__main__":
    # Allow file path as command line argument
    audio_path = sys.argv[1] if len(sys.argv) > 1 else None
    test_single_audio(audio_path)
