"""Image preprocessing and stratified dataset splitting utilities.

Shared by both model training and live inference to guarantee identical
preprocessing (RGB conversion, EXIF orientation handling, resizing, and
MobileNetV2 scaling) and zero data duplication on disk.
"""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_and_preprocess_pil(
    image: Image.Image,
    target_size: Tuple[int, int] = (160, 160),
) -> np.ndarray:
    """Convert a PIL image to a float32 batch tensor scaled for MobileNetV2 [-1, 1]."""
    img = ImageOps.exif_transpose(image).convert("RGB")
    img = img.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    # MobileNetV2 preprocess_input: maps [0, 255] -> [-1.0, 1.0]
    arr = (arr / 127.5) - 1.0
    return arr


def preprocess_image_bytes(
    image_bytes: bytes,
    target_size: Tuple[int, int] = (160, 160),
) -> np.ndarray:
    """Decode raw uploaded image bytes and return a (1, H, W, 3) float32 array."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        tensor = load_and_preprocess_pil(img, target_size=target_size)
    return np.expand_dims(tensor, axis=0)


def preprocess_image_path(
    image_path: str | Path,
    target_size: Tuple[int, int] = (160, 160),
) -> np.ndarray:
    """Load an image file path and return an (H, W, 3) float32 array in [-1, 1]."""
    with Image.open(image_path) as img:
        return load_and_preprocess_pil(img, target_size=target_size)


def build_stratified_splits(
    train_dir: Path,
    valid_dir: Path,
    seed: int = 42,
    test_ratio_of_valid: float = 0.5,
    max_train_per_class: int = 0,
    max_eval_per_class: int = 0,
) -> Dict[str, Any]:
    """Create non-overlapping, stratified train / val / test path lists.

    Original dataset folders remain untouched with zero file duplication.
    - train: sampled from outer `train/`
    - val:   first stratified half of outer `valid/` (used for checkpointing/early stopping)
    - test:  second stratified half of outer `valid/` (strictly held out for final evaluation)
    """
    rng = random.Random(seed)
    class_names = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    if not class_names:
        raise ValueError(f"No class subdirectories found in {train_dir}")

    class_to_idx = {name: i for i, name in enumerate(class_names)}

    train_items: List[Tuple[str, int]] = []
    val_items: List[Tuple[str, int]] = []
    test_items: List[Tuple[str, int]] = []

    for cls in class_names:
        idx = class_to_idx[cls]

        t_dir = train_dir / cls
        t_files = sorted(
            str(f) for f in t_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )
        rng.shuffle(t_files)
        if max_train_per_class and max_train_per_class > 0:
            t_files = t_files[:max_train_per_class]
        train_items.extend((p, idx) for p in t_files)

        v_dir = valid_dir / cls
        if not v_dir.exists():
            raise FileNotFoundError(f"Validation folder missing for class '{cls}': {v_dir}")
        v_files = sorted(
            str(f) for f in v_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )
        rng.shuffle(v_files)
        if max_eval_per_class and max_eval_per_class > 0:
            v_files = v_files[:max_eval_per_class]

        split_idx = max(1, int(round(len(v_files) * (1.0 - test_ratio_of_valid))))
        if split_idx >= len(v_files) and len(v_files) > 1:
            split_idx = len(v_files) - 1

        val_items.extend((p, idx) for p in v_files[:split_idx])
        test_items.extend((p, idx) for p in v_files[split_idx:])

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    rng.shuffle(test_items)

    return {
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "seed": seed,
        "train": train_items,
        "val": val_items,
        "test": test_items,
    }
