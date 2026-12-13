from fastapi import FastAPI, UploadFile, File
import tensorflow as tf
import joblib
import os
from fastapi.middleware.cors import CORSMiddleware
from supabase import create_client, Client
from predict import predict_cat_mood
import tempfile
import uvicorn
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Cat Mood Classifier API")

# CORS middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Supabase configuration
supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")
supabase: Client = create_client(supabase_url, supabase_key)

# Global variables for model and preprocessors
model = None
scaler = None
label_encoder = None

async def download_model_files():
    """Download model files from Supabase storage"""
    global model, scaler, label_encoder
    
    # Create temp directory
    temp_dir = tempfile.mkdtemp()
    
    try:
        # Download files from Supabase
        model_path = os.path.join(temp_dir, "cat_mood_classifier.keras")
        scaler_path = os.path.join(temp_dir, "feature_scaler.joblib")
        encoder_path = os.path.join(temp_dir, "label_encoder.joblib")
        
        # Download from Supabase bucket
        with open(model_path, 'wb+') as f:
            res = supabase.storage.from_('models').download('cat_mood_classifier.keras')
            f.write(res)
            
        with open(scaler_path, 'wb+') as f:
            res = supabase.storage.from_('models').download('feature_scaler.joblib')
            f.write(res)
            
        with open(encoder_path, 'wb+') as f:
            res = supabase.storage.from_('models').download('label_encoder.joblib')
            f.write(res)
        
        # Load the model and preprocessors
        model = tf.keras.models.load_model(model_path)
        scaler = joblib.load(scaler_path)
        label_encoder = joblib.load(encoder_path)
        
    except Exception as e:
        print(f"Error downloading model files: {str(e)}")
        raise e

@app.on_event("startup")
async def startup_event():
    """Initialize the model and preprocessors on startup"""
    await download_model_files()

@app.get("/")
def read_root():
    return {"message": "Cat Mood Classification API"}

@app.post("/predict")
async def predict(audio: UploadFile = File(...)):
    """
    Endpoint to predict cat mood from audio file
    """
    try:
        # Save uploaded file temporarily
        temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        temp_audio.write(await audio.read())
        temp_audio.close()
        
        # Make prediction
        mood, confidence = predict_cat_mood(temp_audio.name, model, scaler, label_encoder)
        
        # Get mood description
        mood_descriptions = {
            'B': "Brushing - Suara kucing saat sedang disisir/dirawat",
            'F': "Food Waiting - Suara kucing saat menunggu makanan",
            'I': "Isolation - Suara kucing saat dalam lingkungan asing/terisolasi",
        }
        
        description = mood_descriptions.get(mood, "Unknown mood")
        
        # Delete temporary file
        os.unlink(temp_audio.name)
        
        return {
            "status": "success",
            "mood": mood,
            "description": description,
            "confidence": float(confidence)
        }
        
    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
