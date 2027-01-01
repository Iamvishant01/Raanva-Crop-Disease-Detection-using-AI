"""Central configuration for the RAANVA application."""

from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATASET_DIR = BASE_DIR / "dataset"
DATASET_ROOT = DATASET_DIR / "Tomato" / "New Plant Diseases Dataset(Augmented)"
TRAIN_DIR = DATASET_ROOT / "train"
VALID_DIR = DATASET_ROOT / "valid"

MODEL_DIR = BASE_DIR / "backend" / "model"
MODEL_PATH = MODEL_DIR / "raanva_tomato_mobilenetv2.keras"
LABELS_PATH = MODEL_DIR / "class_labels.json"
METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"
CONFUSION_MATRIX_PATH = MODEL_DIR / "confusion_matrix.png"
TRAINING_HISTORY_PATH = MODEL_DIR / "training_history.png"
SPLIT_MANIFEST_PATH = MODEL_DIR / "split_manifest.json"
DATASET_SUMMARY_PATH = MODEL_DIR / "dataset_summary.json"
DATASET_STATE_PATH = MODEL_DIR / "dataset_state.json"

# Automatic dataset watcher & retraining configuration
AUTO_TRAIN_ENABLED = os.getenv("AUTO_TRAIN_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}
AUTO_TRAIN_POLL_SECONDS = float(os.getenv("AUTO_TRAIN_POLL_SECONDS", "10"))
AUTO_TRAIN_DEBOUNCE_SECONDS = float(os.getenv("AUTO_TRAIN_DEBOUNCE_SECONDS", "15"))

FRONTEND_DIR = BASE_DIR / "frontend"

# Image / model defaults (overridden by class_labels.json metadata once trained)
DEFAULT_IMAGE_SIZE = (128, 128)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}

# Gemini configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

# Open-Meteo endpoints (free, no API key required)
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
OPEN_METEO_REVERSE_GEOCODING_URL = "https://nominatim.openstreetmap.org/reverse"

# Server defaults
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

MODEL_DIR.mkdir(parents=True, exist_ok=True)
