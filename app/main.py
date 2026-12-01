"""Entry point FastAPI untuk aplikasi web SoleSight."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.features import HAS_HEIF, open_image_bytes
from app.predictor import SoleSightPredictor

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
STATIC_DIR = ROOT_DIR / "static"
SAMPLES_DIR = STATIC_DIR / "samples"

QUICK_SAMPLES = [
    {
        "id": "rapi_1",
        "label": "Rapi #1",
        "expected": "rapi",
        "filename": "rapi_1.jpg",
        "url": "/static/samples/rapi_1.jpg",
    },
    {
        "id": "rapi_2",
        "label": "Rapi #2",
        "expected": "rapi",
        "filename": "rapi_2.jpg",
        "url": "/static/samples/rapi_2.jpg",
    },
    {
        "id": "berantakan_1",
        "label": "Berantakan #1",
        "expected": "berantakan",
        "filename": "berantakan_1.jpg",
        "url": "/static/samples/berantakan_1.jpg",
    },
    {
        "id": "berantakan_2",
        "label": "Berantakan #2",
        "expected": "berantakan",
        "filename": "berantakan_2.jpg",
        "url": "/static/samples/berantakan_2.jpg",
    },
]

predictor: SoleSightPredictor | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global predictor
    predictor = SoleSightPredictor(MODELS_DIR)
    yield


app = FastAPI(
    title="SoleSight — Deteksi Kerapian Rak Sandal & Sepatu",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_predictor() -> SoleSightPredictor:
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model belum selesai dimuat.")
    return predictor


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, object]:
    return {
        "status": "ready" if predictor is not None else "loading",
        "heic_supported": HAS_HEIF,
    }


@app.get("/api/model-info")
async def model_info() -> dict[str, object]:
    return _get_predictor().get_model_info()


@app.get("/api/samples")
async def list_samples() -> dict[str, object]:
    available = [
        item for item in QUICK_SAMPLES if (SAMPLES_DIR / item["filename"]).exists()
    ]
    return {"samples": available}


@app.post("/api/predict")
async def predict_image(
    file: UploadFile = File(...),
    mode: Literal["ensemble", "yolo", "compare"] = Form("ensemble"),
    include_visuals: bool = Form(True),
    include_preview: bool = Form(False),
) -> dict[str, object]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Berkas gambar kosong.")

    try:
        img_pil = open_image_bytes(raw_bytes)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Gagal membaca format gambar ({file.filename}): {exc}",
        ) from exc

    result = _get_predictor().predict(
        img_pil,
        mode=mode,
        include_visuals=include_visuals,
        include_preview=include_preview,
    )
    result["filename"] = file.filename or "frame.jpg"
    return result


@app.post("/api/predict-sample/{sample_id}")
async def predict_sample(
    sample_id: str,
    mode: Literal["ensemble", "yolo", "compare"] = Form("ensemble"),
    include_visuals: bool = Form(True),
) -> dict[str, object]:
    sample = next((item for item in QUICK_SAMPLES if item["id"] == sample_id), None)
    if sample is None:
        raise HTTPException(status_code=404, detail="Sampel tidak ditemukan.")

    sample_path = SAMPLES_DIR / sample["filename"]
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="File sampel belum tersedia.")

    img_pil = open_image_bytes(sample_path.read_bytes())
    result = _get_predictor().predict(
        img_pil, mode=mode, include_visuals=include_visuals, include_preview=False
    )
    result["filename"] = sample["filename"]
    result["sample_id"] = sample_id
    return result
