"""Entry point FastAPI untuk aplikasi web SoleSight."""

from __future__ import annotations

import asyncio
import urllib.error
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.camera import LocalCameraManager, list_local_cameras

from app.esp32 import (
    DEFAULT_ESP32_URL,
    discover_esp32,
    fetch_esp32_capture,
    fetch_esp32_status,
    normalize_esp32_url,
    set_esp32_led,
)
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
camera_manager = LocalCameraManager()


@asynccontextmanager
async def lifespan(_: FastAPI):
    global predictor
    predictor = SoleSightPredictor(MODELS_DIR)
    try:
        yield
    finally:
        camera_manager.stop()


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


def _resolve_esp32_led_state(
    result: dict[str, object],
    mode: Literal["ensemble", "yolo", "compare"],
    threshold: float,
) -> Literal["on", "off"]:
    if mode == "compare":
        candidates = [result.get("ensemble"), result.get("yolo")]
    else:
        candidates = [result.get(mode)]

    for item in candidates:
        if isinstance(item, dict):
            if item.get("prediction") == "berantakan" and float(item.get("confidence", 0.0)) >= threshold:
                return "on"
    return "off"


@app.get("/api/esp32/discover")
async def esp32_discover() -> dict[str, object]:
    return await asyncio.to_thread(discover_esp32)


@app.get("/api/esp32/status")
async def esp32_status(
    url: str = Query(DEFAULT_ESP32_URL),
) -> dict[str, object]:
    try:
        return await asyncio.to_thread(fetch_esp32_status, url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Tidak dapat terhubung ke ESP32 ({url}): {exc}",
        ) from exc


@app.post("/api/esp32/led")
async def esp32_led(
    url: str = Form(DEFAULT_ESP32_URL),
    state: Literal["on", "off"] = Form(...),
) -> dict[str, object]:
    try:
        return await asyncio.to_thread(set_esp32_led, url, state)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gagal mengirim perintah LED ke ESP32 ({url}): {exc}",
        ) from exc


async def _fetch_esp32_image(url: str) -> tuple[str, object]:
    """Ambil dan dekode satu frame RGB dari endpoint /capture ESP32-CAM."""
    try:
        normalized_url = normalize_esp32_url(url)
        raw_bytes = await asyncio.to_thread(fetch_esp32_capture, normalized_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gagal mengambil foto dari ESP32 ({url}/capture): {exc}",
        ) from exc

    try:
        img_pil = open_image_bytes(raw_bytes)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Gagal membaca gambar dari ESP32-CAM: {exc}",
        ) from exc

    return normalized_url, img_pil


async def _apply_esp32_auto_led(
    result: dict[str, object],
    normalized_url: str,
    mode: Literal["ensemble", "yolo", "compare"],
    threshold: float,
) -> None:
    led_state = _resolve_esp32_led_state(result, mode, threshold)
    try:
        result["led_status"] = await asyncio.to_thread(
            set_esp32_led, normalized_url, led_state
        )
    except Exception as exc:
        result["led_status"] = {
            "ok": False,
            "state": led_state,
            "error": str(exc),
        }


@app.post("/api/esp32/capture-predict")
async def esp32_capture_predict(
    url: str = Form(DEFAULT_ESP32_URL),
    mode: Literal["ensemble", "yolo", "compare"] = Form("ensemble"),
    include_visuals: bool = Form(True),
    auto_led: bool = Form(True),
    threshold: float = Form(60.0),
) -> dict[str, object]:
    normalized_url, img_pil = await _fetch_esp32_image(url)

    result = await asyncio.to_thread(
        _get_predictor().predict,
        img_pil,
        mode=mode,
        include_visuals=include_visuals,
        include_preview=True,
    )
    result["filename"] = "esp32_capture.jpg"
    result["esp32_url"] = normalized_url

    if auto_led:
        await _apply_esp32_auto_led(result, normalized_url, mode, threshold)

    return result


@app.post("/api/esp32/watch-frame")
async def esp32_watch_frame(
    url: str = Form(DEFAULT_ESP32_URL),
    mode: Literal["ensemble", "yolo", "compare"] = Form("ensemble"),
    allow_classify: bool = Form(False),
    include_visuals: bool = Form(True),
    auto_led: bool = Form(True),
    threshold: float = Form(60.0),
    person_conf: float = Form(0.40),
) -> dict[str, object]:
    """Pantau frame ESP32 untuk deteksi manusia dan klasifikasi otomatis saat frame kembali kosong."""
    normalized_url, img_pil = await _fetch_esp32_image(url)
    pred_service = _get_predictor()

    person_info = await asyncio.to_thread(
        pred_service.detect_person,
        img_pil,
        conf_threshold=person_conf,
        include_preview=True,
    )

    response: dict[str, object] = {
        "esp32_url": normalized_url,
        "person": person_info,
        "classified": False,
        "classification": None,
    }

    if allow_classify and not person_info["person_detected"]:
        cls_result = await asyncio.to_thread(
            pred_service.predict,
            img_pil,
            mode=mode,
            include_visuals=include_visuals,
            include_preview=True,
        )
        cls_result["filename"] = "esp32_auto_capture.jpg"
        cls_result["esp32_url"] = normalized_url
        if auto_led:
            await _apply_esp32_auto_led(cls_result, normalized_url, mode, threshold)
        response["classified"] = True
        response["classification"] = cls_result

    return response


@app.get("/api/camera/devices")
async def camera_devices() -> dict[str, object]:
    return {
        "devices": list_local_cameras(),
        "active": camera_manager.status(),
    }


@app.post("/api/camera/start")
async def camera_start(device: int = Query(..., ge=0)) -> dict[str, object]:
    try:
        await asyncio.to_thread(camera_manager.start, device)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"ok": True, "device": device, "status": camera_manager.status()}


@app.post("/api/camera/stop")
async def camera_stop() -> dict[str, object]:
    await asyncio.to_thread(camera_manager.stop)
    return {"ok": True}


@app.get("/api/camera/stream")
async def camera_stream(device: int = Query(..., ge=0)) -> StreamingResponse:
    try:
        await asyncio.to_thread(camera_manager.start, device)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    async def _mjpeg_generator():
        try:
            while True:
                status = camera_manager.status()
                if not status["active"] or status["device_index"] != device:
                    break
                try:
                    jpg_bytes = await asyncio.to_thread(
                        camera_manager.get_latest_jpeg, device, 80
                    )
                except RuntimeError:
                    break
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg_bytes + b"\r\n"
                )
                await asyncio.sleep(0.045)
        except asyncio.CancelledError:
            pass

    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.post("/api/camera/predict")
async def camera_predict(
    device: int = Form(..., ge=0),
    mode: Literal["ensemble", "yolo", "compare"] = Form("ensemble"),
    include_visuals: bool = Form(False),
    include_preview: bool = Form(False),
) -> dict[str, object]:
    try:
        img_pil = await asyncio.to_thread(camera_manager.get_latest_pil, device)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    result = await asyncio.to_thread(
        _get_predictor().predict,
        img_pil,
        mode=mode,
        include_visuals=include_visuals,
        include_preview=include_preview,
    )
    result["filename"] = f"camera_video{device}.jpg"
    result["device"] = device
    return result
