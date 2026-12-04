"""
REST API of the classifier built with FastAPI.

Endpoints:
    GET  /           home page with a link to the interactive documentation
    GET  /health     health check (Docker HEALTHCHECK, CI smoke test, Render)
    POST /predict  prediction ##(form data: op, a, b)
"""

import io
from pathlib import Path

from fastapi import FastAPI, Form, Request, HTTPException, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError

from mylib.preprocessing import resize
from mylib.classifier import predict

# Create an instance of FastAPI
app = FastAPI(
    title="API of the Classifier using FastAPI",
    description="API to classify images using mylib.classifier",
    version="1.1.0",
)

# The templates folder is located relative to this file, so the API works
# whatever the working directory is (locally, in Docker or in the tests)
TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=TEMPLATES_DIR)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """Home page with a link to the interactive documentation (/docs)."""
    return templates.TemplateResponse(request, "home.html")


@app.get("/health")
def health():
    """Health check: it answers while the API is running."""
    return {"status": "ok"}


@app.post("/predict")
async def predict_image(
    file: UploadFile = File(...), width: int = Form(32), height: int = Form(32)
):
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Invalid image file") from exc

    resized_img = resize(img, (width, height))
    prediction = predict(resized_img)
    return {"prediction": prediction}


# Entry point (for direct execution only: python -m api.api)
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.api:app", host="0.0.0.0", port=8000, reload=True)
