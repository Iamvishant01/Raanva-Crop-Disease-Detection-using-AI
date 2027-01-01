"""FastAPI backend entry point for RAANVA Crop Disease Detection & Prediction."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config import (
    ALLOWED_IMAGE_TYPES,
    CONFUSION_MATRIX_PATH,
    FRONTEND_DIR,
    MAX_UPLOAD_BYTES,
    METRICS_PATH,
    TRAINING_HISTORY_PATH,
)
from backend.disease_analysis.risk_analysis import analyze_environmental_risk
from backend.disease_analysis.soil_estimation import estimate_soil_condition
from backend.services.gemini_service import generate_agricultural_report
from backend.services.predictor import ModelNotReadyError, predictor_service
from backend.training.auto_trainer import AutoTrainerService
from backend.weather.weather_service import (
    WeatherServiceError,
    fetch_weather,
    geocode_place,
)

auto_trainer = AutoTrainerService(on_model_updated=predictor_service.reload)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    auto_trainer.start()
    try:
        yield
    finally:
        auto_trainer.stop()


class AutoTrainConfigRequest(BaseModel):
    enabled: bool


app = FastAPI(
    title="RAANVA — AI Crop Disease Detection & Environmental Risk API",
    version="1.1.0",
    lifespan=lifespan,
    description=(
        "Intelligent agricultural decision-support API combining a trained TensorFlow/Keras "
        "MobileNetV2 plant disease classifier with automatic dataset-change retraining, "
        "Open-Meteo weather & rainfall analysis, estimated soil moisture classification, "
        "environmental risk rules, and official Google GenAI (Gemini) reporting."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _read_and_validate_image(upload: UploadFile) -> bytes:
    content_type = (upload.content_type or "").lower()
    filename = (upload.filename or "").lower()
    valid_ext = filename.endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp"))
    if content_type and content_type not in ALLOWED_IMAGE_TYPES and not valid_ext:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Please upload a JPG, PNG, or WebP leaf image.",
        )
    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image file is too large (max 10 MB). Please upload a smaller image.",
        )
    return data


@app.get("/api/health")
async def health_check():
    """Return service readiness, ML model status, Gemini status, and auto-trainer status."""
    meta = predictor_service.get_metadata()
    gemini_configured = bool(os.getenv("GEMINI_API_KEY", "").strip())
    tr = auto_trainer.get_status()
    return {
        "status": "ok",
        "app": "RAANVA",
        "model_ready": meta["model_ready"],
        "model_architecture": meta.get("model_architecture"),
        "num_classes": meta.get("num_classes"),
        "crops": meta.get("crops", []),
        "gemini_api_configured": gemini_configured,
        "auto_train": {
            "enabled": tr["auto_train_enabled"],
            "watcher_running": tr["watcher_running"],
            "is_training": tr["is_training"],
            "phase": tr["phase"],
            "change_detected": tr["change_detected"],
        },
    }


@app.get("/api/training/status")
async def get_training_status():
    """Return live dataset watcher and automatic retraining status."""
    return auto_trainer.get_status()


@app.post("/api/training/check")
async def check_and_retrain(force: bool = Query(False, description="Set true to force retraining even if unchanged")):
    """Scan dataset/ immediately and start background retraining if changed (or force=true)."""
    return auto_trainer.trigger_training(force=force, reason="api_check")


@app.post("/api/training/config")
async def update_training_config(payload: AutoTrainConfigRequest):
    """Enable or disable automatic dataset-triggered retraining."""
    return auto_trainer.set_enabled(payload.enabled)


@app.get("/api/model-info")
async def get_model_info():
    """Return trained model metadata, classes, and real evaluation metrics."""
    meta = predictor_service.get_metadata()
    metrics = None
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {
        "model": meta,
        "metrics": metrics,
        "artifacts": {
            "confusion_matrix_available": CONFUSION_MATRIX_PATH.exists(),
            "training_history_available": TRAINING_HISTORY_PATH.exists(),
        },
    }


@app.get("/api/model-artifacts/{artifact_name}")
async def get_model_artifact(artifact_name: str):
    """Serve saved confusion matrix or training history plot."""
    mapping = {
        "confusion_matrix.png": CONFUSION_MATRIX_PATH,
        "training_history.png": TRAINING_HISTORY_PATH,
    }
    path = mapping.get(artifact_name)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="Requested model artifact not found.")
    return FileResponse(path, media_type="image/png")


@app.get("/api/geocode")
async def geocode_location(q: str = Query(..., min_length=2, description="Village, city, or district name")):
    """Convert a manual location query to latitude/longitude using Open-Meteo Geocoding."""
    try:
        return await geocode_place(q)
    except WeatherServiceError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/weather")
async def get_weather(
    lat: Optional[float] = Query(None, ge=-90, le=90),
    lon: Optional[float] = Query(None, ge=-180, le=180),
    location: Optional[str] = Query(None, description="Manual location name if coordinates omitted"),
):
    """Fetch current weather, rainfall history (24h/7d), forecast, and ET0 from Open-Meteo."""
    resolved_name = None
    try:
        if lat is None or lon is None:
            if not location or not location.strip():
                raise HTTPException(
                    status_code=400,
                    detail="Provide either latitude & longitude (lat, lon) or a location name.",
                )
            geo = await geocode_place(location)
            lat = geo["latitude"]
            lon = geo["longitude"]
            resolved_name = geo["display_name"]
        return await fetch_weather(lat, lon, location_name=resolved_name)
    except WeatherServiceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/predict")
async def predict_disease(
    image: UploadFile = File(...),
    top_k: int = Form(3),
):
    """Run disease detection on an uploaded plant leaf image using the trained ML model."""
    image_bytes = await _read_and_validate_image(image)
    try:
        result = predictor_service.predict_bytes(image_bytes, top_k=max(1, min(top_k, 10)))
        return result
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/analyze")
async def analyze_crop_report(
    image: UploadFile = File(...),
    crop_type: str = Form("Tomato"),
    latitude: Optional[float] = Form(None),
    longitude: Optional[float] = Form(None),
    location_name: Optional[str] = Form(None),
    manual_soil_type: Optional[str] = Form(None),
    manual_soil_moisture: Optional[str] = Form(None),
    manual_irrigation_notes: Optional[str] = Form(None),
    language: str = Form("en"),
):
    """Full RAANVA pipeline: ML prediction + Weather + Rainfall + Soil + Risk + Gemini Report."""
    image_bytes = await _read_and_validate_image(image)

    # 1. Primary image classification via trained TensorFlow/Keras model
    try:
        prediction = predictor_service.predict_bytes(image_bytes, top_k=4)
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # 2. Resolve location and fetch weather + rainfall analysis (gracefully handles offline mode)
    weather_data = None
    weather_error = None
    resolved_label = location_name.strip() if location_name and location_name.strip() else None

    try:
        lat, lon = latitude, longitude
        if lat is None or lon is None:
            if resolved_label:
                geo = await geocode_place(resolved_label)
                lat = geo["latitude"]
                lon = geo["longitude"]
                resolved_label = geo["display_name"]
            else:
                weather_error = (
                    "Location was not provided. Share device GPS or enter a village/city name "
                    "to include local weather, rainfall, and soil-moisture estimates."
                )
        if lat is not None and lon is not None:
            weather_data = await fetch_weather(lat, lon, location_name=resolved_label)
    except WeatherServiceError as exc:
        weather_error = str(exc)

    # 3. Soil estimation & environmental disease risk analysis
    if weather_data is not None:
        current = weather_data["current"]
        rainfall = weather_data["rainfall"]
        soil_data = estimate_soil_condition(
            temperature_c=current.get("temperature_c"),
            relative_humidity_pct=current.get("relative_humidity_pct"),
            rainfall_prev_24h_mm=rainfall.get("rainfall_prev_24h_mm"),
            rainfall_prev_7d_mm=rainfall.get("rainfall_prev_7d_mm"),
            rainfall_next_24h_mm=rainfall.get("rainfall_next_24h_mm"),
            hours_since_last_rain=rainfall.get("hours_since_last_rain"),
            et0_prev_24h_mm=rainfall.get("et0_prev_24h_mm"),
            currently_raining=bool(rainfall.get("currently_raining", False)),
            manual_soil_type=manual_soil_type,
            manual_soil_moisture=manual_soil_moisture,
            manual_irrigation_notes=manual_irrigation_notes,
        )
        risk_data = analyze_environmental_risk(
            prediction=prediction,
            weather=weather_data,
            soil=soil_data,
        )
    else:
        soil_data = {
            "classification": "Unavailable",
            "classification_mr": "उपलब्ध नाही (Unavailable)",
            "is_estimate": True,
            "disclaimer": (
                "Weather data could not be retrieved, so weather-based soil condition cannot be estimated right now."
            ),
            "disclaimer_mr": (
                "हवामान माहिती उपलब्ध नसल्याने मातीच्या ओलाव्याचा अंदाज काढता आलेला नाही."
            ),
            "driving_factors": [],
            "manual_overrides": {
                "provided": any([manual_soil_type, manual_soil_moisture, manual_irrigation_notes]),
                "soil_type": manual_soil_type,
                "observed_moisture": manual_soil_moisture,
                "irrigation_notes": manual_irrigation_notes,
            },
        }
        risk_data = analyze_environmental_risk(
            prediction=prediction,
            weather={"current": {}, "rainfall": {}},
            soil=soil_data,
        )

    # 4. AI agricultural report via official Google GenAI SDK (or transparent grounded fallback)
    ai_report = generate_agricultural_report(
        prediction=prediction,
        crop_type=crop_type.strip() or "Tomato",
        weather=weather_data or {"current": {}, "rainfall": {}, "location": {}},
        soil=soil_data,
        risk_analysis=risk_data,
        language=language,
    )

    return {
        "crop_type": crop_type.strip() or "Tomato",
        "language": "mr" if language.lower().startswith("mr") else "en",
        "prediction": prediction,
        "weather": weather_data,
        "weather_error": weather_error,
        "soil_estimation": soil_data,
        "risk_analysis": risk_data,
        "ai_report": ai_report,
    }


# Serve the static frontend from / (must be mounted after /api routes)
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    async def serve_index():
        return FileResponse(FRONTEND_DIR / "index.html")
else:
    @app.get("/")
    async def root_fallback():
        return JSONResponse({"message": "RAANVA API is running. Frontend directory not found."})
