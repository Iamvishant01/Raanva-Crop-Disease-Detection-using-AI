"""Reusable TensorFlow/Keras disease prediction service for RAANVA."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from backend.config import LABELS_PATH, MODEL_PATH, DEFAULT_IMAGE_SIZE
from backend.training.preprocessing import preprocess_image_bytes


class ModelNotReadyError(RuntimeError):
    """Raised when the trained model artifact is not found or failed to load."""


class DiseasePredictor:
    """Lazy-loading singleton wrapper around the trained RAANVA MobileNetV2 model."""

    def __init__(self, model_path: Path = MODEL_PATH, labels_path: Path = LABELS_PATH):
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        self._lock = threading.RLock()
        self._model = None
        self._labels_meta: Optional[Dict[str, Any]] = None
        self._classes: List[Dict[str, Any]] = []
        self._image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE

    def is_ready(self) -> bool:
        return self.model_path.exists() and self.labels_path.exists()

    def load(self, force: bool = False) -> None:
        with self._lock:
            if not force and self._model is not None and self._labels_meta is not None:
                return
            if not self.model_path.exists():
                raise ModelNotReadyError(
                    f"Trained model file not found at {self.model_path}. "
                    "Run `python -m backend.training.train_model` first."
                )
            if not self.labels_path.exists():
                raise ModelNotReadyError(
                    f"Class labels file not found at {self.labels_path}. "
                    "Run `python -m backend.training.train_model` first."
                )

            import tensorflow as tf

            meta = json.loads(self.labels_path.read_text(encoding="utf-8"))
            img_sz = meta.get("image_size", list(DEFAULT_IMAGE_SIZE))
            new_model = tf.keras.models.load_model(self.model_path, compile=False)
            self._image_size = (int(img_sz[0]), int(img_sz[1]))
            self._classes = meta["classes"]
            self._labels_meta = meta
            self._model = new_model

    def reload(self) -> None:
        """Thread-safely reload updated model artifacts after auto-retraining."""
        self.load(force=True)

    def get_metadata(self) -> Dict[str, Any]:
        if not self.is_ready():
            return {"model_ready": False, "model_path": str(self.model_path)}
        self.load()
        with self._lock:
            crops = self._labels_meta.get("crops") or sorted(
                {c.get("crop") or c["display_name"].split(" - ", 1)[0] for c in self._classes}
            )
            return {
                "model_ready": True,
                "model_architecture": self._labels_meta.get("model_architecture"),
                "model_file": self.model_path.name,
                "image_size": list(self._image_size),
                "num_classes": len(self._classes),
                "crops": crops,
                "trained_at_utc": self._labels_meta.get("trained_at_utc"),
                "classes": self._classes,
            }

    def predict_bytes(self, image_bytes: bytes, top_k: int = 3) -> Dict[str, Any]:
        """Run real model inference on raw image bytes and return top predictions."""
        self.load()
        with self._lock:
            image_size = self._image_size
            model = self._model
            classes = list(self._classes)
            arch = self._labels_meta.get("model_architecture")

        try:
            batch = preprocess_image_bytes(image_bytes, target_size=image_size)
        except Exception as exc:
            raise ValueError("Uploaded file could not be decoded as a valid image.") from exc

        probs = model.predict(batch, verbose=0)[0]
        probs = np.asarray(probs, dtype=np.float64)

        order = np.argsort(probs)[::-1]
        top_idx = int(order[0])
        top_cls = classes[top_idx]
        confidence = float(probs[top_idx])

        alternatives = []
        for idx in order[1 : max(1, top_k)]:
            i = int(idx)
            c = classes[i]
            alternatives.append(
                {
                    "index": i,
                    "raw_label": c["raw_label"],
                    "display_name": c["display_name"],
                    "is_healthy": bool(c.get("is_healthy", False)),
                    "confidence": round(float(probs[i]), 6),
                    "confidence_pct": round(float(probs[i]) * 100.0, 2),
                }
            )

        return {
            "raw_label": top_cls["raw_label"],
            "display_name": top_cls["display_name"],
            "is_healthy": bool(top_cls.get("is_healthy", False)),
            "confidence": round(confidence, 6),
            "confidence_pct": round(confidence * 100.0, 2),
            "alternative_predictions": alternatives,
            "model_architecture": arch,
            "image_size_used": list(image_size),
        }


predictor_service = DiseasePredictor()
