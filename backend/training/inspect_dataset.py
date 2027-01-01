"""Dataset inspection script for the RAANVA tomato leaf dataset.

Reads only the outer train/ and valid/ directories inside:
  dataset/Tomato/New Plant Diseases Dataset(Augmented)/
and ignores the identical nested duplicate folder without modifying or
duplicating any original files.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Any

from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from backend.config import (
    DATASET_ROOT,
    TRAIN_DIR,
    VALID_DIR,
    DATASET_SUMMARY_PATH,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def format_class_name(raw_name: str) -> str:
    """Convert raw folder label like 'Tomato___Early_blight' to readable name."""
    if "___" in raw_name:
        crop, disease = raw_name.split("___", 1)
    else:
        crop, disease = "Tomato", raw_name
    disease_clean = disease.replace("_", " ").strip()
    if disease_clean.lower() == "healthy":
        return f"{crop.strip()} - Healthy"
    return f"{crop.strip()} - {disease_clean}"


def inspect_split(split_dir: Path, verify_images: bool = False) -> Dict[str, Any]:
    if not split_dir.exists():
        raise FileNotFoundError(f"Dataset split directory not found: {split_dir}")

    class_counts: Dict[str, int] = {}
    extensions: Counter[str] = Counter()
    sample_dimensions: Counter[str] = Counter()
    corrupt_files: list[str] = []

    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        files = [
            f for f in class_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        ]
        class_counts[class_dir.name] = len(files)
        for idx, fpath in enumerate(files):
            extensions[fpath.suffix.lower()] += 1
            if verify_images or idx < 3:
                try:
                    with Image.open(fpath) as img:
                        img.verify()
                    if idx < 3:
                        with Image.open(fpath) as img2:
                            sample_dimensions[f"{img2.size[0]}x{img2.size[1]} ({img2.mode})"] += 1
                except Exception:
                    corrupt_files.append(str(fpath))

    return {
        "path": str(split_dir),
        "total_images": sum(class_counts.values()),
        "num_classes": len(class_counts),
        "class_counts": class_counts,
        "extensions": dict(extensions),
        "sample_dimensions": dict(sample_dimensions),
        "corrupt_files_found": len(corrupt_files),
        "corrupt_files_sample": corrupt_files[:10],
    }


def inspect_dataset(verify_images: bool = False, save_report: bool = True) -> Dict[str, Any]:
    nested_duplicate = DATASET_ROOT / "New Plant Diseases Dataset(Augmented)"
    train_info = inspect_split(TRAIN_DIR, verify_images=verify_images)
    valid_info = inspect_split(VALID_DIR, verify_images=verify_images)

    raw_classes = sorted(set(train_info["class_counts"]) | set(valid_info["class_counts"]))
    healthy_classes = [c for c in raw_classes if "healthy" in c.lower()]

    summary: Dict[str, Any] = {
        "dataset_root": str(DATASET_ROOT),
        "nested_duplicate_detected": nested_duplicate.exists(),
        "nested_duplicate_note": (
            "A nested duplicate directory exists inside dataset_root. "
            "It is kept intact on disk and strictly excluded from training/evaluation."
            if nested_duplicate.exists()
            else "No nested duplicate directory detected."
        ),
        "classes": [
            {
                "index": i,
                "raw_label": cls,
                "display_name": format_class_name(cls),
                "is_healthy": "healthy" in cls.lower(),
                "train_count": train_info["class_counts"].get(cls, 0),
                "valid_count": valid_info["class_counts"].get(cls, 0),
            }
            for i, cls in enumerate(raw_classes)
        ],
        "num_classes": len(raw_classes),
        "healthy_classes": healthy_classes,
        "total_images_outer": train_info["total_images"] + valid_info["total_images"],
        "splits": {
            "train": train_info,
            "valid": valid_info,
        },
        "full_verification_run": verify_images,
    }

    if save_report:
        DATASET_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        DATASET_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


if __name__ == "__main__":
    report = inspect_dataset(verify_images=False, save_report=True)
    print(f"Dataset root: {report['dataset_root']}")
    print(f"Nested duplicate detected (excluded): {report['nested_duplicate_detected']}")
    print(f"Classes ({report['num_classes']}):")
    for c in report["classes"]:
        tag = " [HEALTHY]" if c["is_healthy"] else ""
        print(f"  {c['index']:2d}. {c['raw_label']:48s} train={c['train_count']:5d}  valid={c['valid_count']:4d}{tag}")
    print(f"Total outer images: {report['total_images_outer']}")
    print(f"Saved summary to: {DATASET_SUMMARY_PATH}")
