"""
Integration testing with the API
"""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from api.api import app

TEST_IMAGE = Path(__file__).parent.parent / "img.png"


@pytest.fixture
def client():
    """Testing client from FastAPI."""
    return TestClient(app)


def test_home_endpoint(client):
    """Verify that the endpoint / returns the home page."""
    response = client.get("/")
    assert response.status_code == 200
    assert "Classifier" in response.text


def test_health_endpoint(client):
    """Verify that the health check answers."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict(client):
    """Verify that the endpoint /calculate performs every operation correctly."""
    with open(TEST_IMAGE, "rb") as img_file:
        response = client.post(
            "/predict",
            data={"width": 64, "height": 64},
            files={"file": ("test.png", img_file, "image/png")},
        )
    assert response.status_code == 200
    assert response.json() == {"prediction": "Cat"} or response.json() == {
        "prediction": "Dog"
    }


def test_invalid_parameters(client):
    """Verify that non-numeric parameters are rejected."""
    with open(TEST_IMAGE, "rb") as img_file:
        response = client.post(
            "/predict",
            data={"width": "a", "height": 64},
            files={"file": ("test.png", img_file, "image/png")},
        )
    assert response.status_code == 422  # FastAPI returns 422 for validation errors
    assert "detail" in response.json()


def test_missing_parameters(client):
    """Verify that missing parameters are rejected."""
    response = client.post(
        "/predict",
        data={"width": 64, "height": 64},
    )
    assert response.status_code == 422  # FastAPI returns 422 for validation errors
    assert "detail" in response.json()
