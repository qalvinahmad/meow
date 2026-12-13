import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api import app
from config import WEB_PATH

SAMPLE = sorted((ROOT / "web" / "public" / "samples").glob("*.wav"))[0]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as client:
        yield client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict(client):
    response = client.post("/predict", files={"audio": (SAMPLE.name, SAMPLE.read_bytes())})
    assert response.status_code == 200
    body = response.json()
    assert body["mood"] in body["scores"]
    assert sum(body["scores"].values()) == pytest.approx(1, abs=0.001)


def test_unreadable_audio_is_rejected(client):
    response = client.post("/predict", files={"audio": ("not-audio.wav", b"hello")})
    assert response.status_code == 422


@pytest.mark.skipif(not WEB_PATH.is_dir(), reason="run `npm run build` in web/ first")
def test_landing_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "<html" in response.text
