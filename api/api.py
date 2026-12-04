"""
REST API of the classifier built with FastAPI.

Endpoints:
    GET  /           home page with a link to the interactive documentation
    GET  /health     health check (Docker HEALTHCHECK, CI smoke test, Render)
    POST /predict  prediction ##(form data: op, a, b)
"""

import os
import tempfile
import subprocess
from pathlib import Path

from fastapi import FastAPI, Form, Request, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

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
    # 1. Save the uploaded image to a temporary file
    suffix = os.path.splitext(file.filename)[1] or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        # 2. Run your CLI command using the temp file path and positional size
        result = subprocess.run(
            [
                "uv",
                "run",
                "python",
                "-m",
                "cli.cli",
                "predict",
                tmp_path,
                str(width),
                str(height),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        # 3. Return whatever your CLI printed via click.echo()
        return {"prediction": result.stdout.strip()}

    finally:
        # 4. Clean up the temporary image file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# Entry point (for direct execution only: python -m api.api)
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.api:app", host="0.0.0.0", port=8000, reload=True)
