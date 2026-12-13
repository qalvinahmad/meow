"""Landing page at / (after `npm run build` in web/), prediction API at /predict, interactive docs at /docs."""
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from config import WEB_PATH
from predict_service import CatMoodPredictor

MAX_BYTES = 10 * 1024 * 1024
log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    app.state.predictor = CatMoodPredictor()
    yield


app = FastAPI(title="Meow API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(audio: UploadFile = File(...)):
    content = audio.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "Audio file is larger than 10 MB")

    suffix = Path(audio.filename or "").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
        temp.write(content)
    try:
        return app.state.predictor.predict(temp.name)
    except Exception as error:
        log.warning("Prediction failed: %s", error)
        raise HTTPException(422, "Could not read this audio. Send a WAV or MP3 file with sound in it.")
    finally:
        os.unlink(temp.name)


if WEB_PATH.is_dir():
    app.mount("/", StaticFiles(directory=WEB_PATH, html=True), name="web")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", 8000)))
