"""Universal dataset discovery, deduplication, and fingerprinting for RAANVA.

Scans the entire `dataset/` directory so that:
- Existing `Tomato/New Plant Diseases Dataset(Augmented)/train|valid/<class>/` works unchanged.
- Newly added crops or datasets (either with train/valid subfolders OR plain
  `<Crop>/<Class>/<images>` folders) are discovered automatically.
- Identical nested duplicate folders (e.g., Kaggle double-extracted archives)
  are detected and skipped automatically without modifying files on disk.
- A fast SHA-256 fingerprint (class paths, image counts, total bytes, max mtime)
  detects any added, removed, or modified dataset images quickly.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SKIP_DIR_NAMES = {"__pycache__", ".git", ".ipynb_checkpoints"}


def _is_image_file(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS


def _scan_dir_images(directory: Path) -> Tuple[int, int, int, List[str]]:
    """Fast os.scandir image scan returning (count, total_bytes, max_mtime_int, file_paths)."""
    count = 0
    total_bytes = 0
    max_mtime = 0
    files: List[str] = []
    try:
        with os.scandir(directory) as it:
            for entry in it:
                if entry.is_file(follow_symlinks=False) and _is_image_file(entry.name):
                    st = entry.stat(follow_symlinks=False)
                    count += 1
                    total_bytes += st.st_size
                    mt = int(st.st_mtime)
                    if mt > max_mtime:
                        max_mtime = mt
                    files.append(entry.path)
    except OSError:
        return 0, 0, 0, []
    files.sort()
    return count, total_bytes, max_mtime, files


def _derive_class_label(dataset_root: Path, class_dir: Path, split_role: str) -> str:
    """Derive a clean, unique `<Crop>___<Class>` label from folder hierarchy."""
    raw = class_dir.name.strip()
    if "___" in raw:
        return raw

    # Try to infer crop name from ancestor directory under dataset_root
    rel_parts = list(class_dir.relative_to(dataset_root).parts)
    # Remove the class folder itself
    ancestors = rel_parts[:-1]
    if split_role in {"train", "valid", "val", "test"} and ancestors:
        # Remove split directory if directly above class folder
        if ancestors[-1].lower() in {"train", "valid", "val", "validation", "test"}:
            ancestors = ancestors[:-1]

    # Pick the most meaningful top-level crop folder name (skip generic wrapper names)
    generic = {"new plant diseases dataset(augmented)", "dataset", "data", "images", "archive", "augmented"}
    crop_candidates = [p for p in ancestors if p.strip().lower() not in generic]
    if crop_candidates:
        crop = crop_candidates[0].strip().replace(" ", "_")
        # Avoid duplicating crop prefix if class already starts with it
        if raw.lower().startswith(crop.lower()):
            return raw
        return f"{crop}___{raw}"
    return f"Crop___{raw}"


def _detect_split_role(class_dir: Path) -> str:
    parent_name = class_dir.parent.name.strip().lower()
    if parent_name in {"train", "training"}:
        return "train"
    if parent_name in {"valid", "val", "validation"}:
        return "valid"
    if parent_name in {"test", "testing"}:
        return "test"
    return "unspecified"


def _is_inside_duplicate_subtree(class_dir: Path, root: Path) -> bool:
    """Detect Kaggle-style double-nested identical folders like X/X/train/..."""
    parts = class_dir.relative_to(root).parts
    # If the exact same directory name appears twice consecutively in the path,
    # check whether the sibling parent already holds the same immediate subfolders.
    for i in range(1, len(parts)):
        if parts[i].lower() == parts[i - 1].lower():
            outer = root.joinpath(*parts[:i])
            inner = outer / parts[i]
            if outer.exists() and inner.exists():
                outer_subs = {p.name.lower() for p in outer.iterdir() if p.is_dir() and p != inner}
                inner_subs = {p.name.lower() for p in inner.iterdir() if p.is_dir()}
                if outer_subs and inner_subs and outer_subs.issubset(inner_subs):
                    return True
    return False


def discover_datasets(dataset_root: Path, include_file_paths: bool = False) -> Dict[str, Any]:
    """Discover all non-duplicate image class folders under `dataset_root`.

    Returns a summary with classes, crops, split counts, and a deterministic
    SHA-256 fingerprint suitable for cheap change detection.
    """
    dataset_root = Path(dataset_root)
    if not dataset_root.exists():
        return {
            "dataset_root": str(dataset_root),
            "exists": False,
            "fingerprint": "missing",
            "total_images": 0,
            "num_classes": 0,
            "crops": [],
            "classes": {},
            "skipped_duplicates": [],
            "ignored_dirs": [],
        }

    # Walk bottom-up via os.walk to find leaf/image-containing directories
    classes_map: Dict[str, Dict[str, Any]] = {}
    skipped_duplicates: List[str] = []
    fingerprint_records: List[str] = []
    total_images = 0

    for dirpath, dirnames, filenames in os.walk(dataset_root):
        # Prune ignored folders and duplicate nested subtrees early for speed
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in SKIP_DIR_NAMES and not d.startswith(".")
        )
        cur = Path(dirpath)
        if cur == dataset_root:
            continue

        if _is_inside_duplicate_subtree(cur, dataset_root):
            skipped_duplicates.append(str(cur.relative_to(dataset_root)))
            dirnames[:] = []
            continue

        has_images = any(_is_image_file(fn) for fn in filenames)
        if not has_images:
            continue

        count, total_bytes, max_mtime, file_paths = _scan_dir_images(cur)
        if count == 0:
            continue

        split_role = _derive_role = _detect_split_role(cur)
        label = _derive_class_label(dataset_root, cur, split_role)
        rel_dir = str(cur.relative_to(dataset_root)).replace("\\", "/")

        entry = classes_map.setdefault(
            label,
            {
                "raw_label": label,
                "crop": label.split("___", 1)[0].replace("_", " ").strip() if "___" in label else "Crop",
                "train_count": 0,
                "valid_count": 0,
                "test_count": 0,
                "unspecified_count": 0,
                "source_dirs": [],
            },
        )
        if include_file_paths:
            entry.setdefault("train_files", [])
            entry.setdefault("valid_files", [])
            entry.setdefault("test_files", [])
            entry.setdefault("unspecified_files", [])

        key_prefix = split_role if split_role in {"train", "valid", "test"} else "unspecified"
        entry[f"{key_prefix}_count"] += count
        entry["source_dirs"].append(rel_dir)
        if include_file_paths:
            entry[f"{key_prefix}_files"].extend(file_paths)

        total_images += count
        fingerprint_records.append(f"{rel_dir}|{label}|{key_prefix}|{count}|{total_bytes}|{max_mtime}")

    fingerprint_records.sort()
    fp_hash = hashlib.sha256("\n".join(fingerprint_records).encode("utf-8")).hexdigest()

    sorted_classes = {k: classes_map[k] for k in sorted(classes_map.keys())}
    crops = sorted({v["crop"] for v in sorted_classes.values()})

    return {
        "dataset_root": str(dataset_root),
        "exists": True,
        "fingerprint": fp_hash,
        "total_images": total_images,
        "num_classes": len(sorted_classes),
        "crops": crops,
        "classes": sorted_classes,
        "skipped_duplicates": skipped_duplicates,
    }


def build_universal_stratified_splits(
    dataset_root: Path,
    seed: int = 42,
    test_ratio_of_valid: float = 0.5,
    max_train_per_class: int = 0,
    max_eval_per_class: int = 0,
) -> Dict[str, Any]:
    """Build non-overlapping train/val/test path lists across ALL discovered datasets.

    Handles both:
    - Datasets that already have `train/` and `valid/` (and optionally `test/`).
    - Newly dropped datasets with plain `<Crop>/<Class>/*.jpg` folders
      (automatically split 70% train / 15% val / 15% test per class).
    """
    info = discover_datasets(dataset_root, include_file_paths=True)
    if info["num_classes"] < 2:
        raise ValueError(
            f"Need at least 2 image classes to train a classifier; found {info['num_classes']} in {dataset_root}."
        )

    rng = random.Random(seed)
    class_names = sorted(info["classes"].keys())
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    train_items: List[Tuple[str, int]] = []
    val_items: List[Tuple[str, int]] = []
    test_items: List[Tuple[str, int]] = []

    for cls in class_names:
        idx = class_to_idx[cls]
        rec = info["classes"][cls]

        t_files = list(rec.get("train_files", []))
        v_files = list(rec.get("valid_files", []))
        te_files = list(rec.get("test_files", []))
        u_files = list(rec.get("unspecified_files", []))

        # Deduplicate paths within a class just in case
        t_files = sorted(set(t_files))
        v_files = sorted(set(v_files))
        te_files = sorted(set(te_files))
        u_files = sorted(set(u_files))

        rng.shuffle(t_files)
        rng.shuffle(v_files)
        rng.shuffle(te_files)
        rng.shuffle(u_files)

        # Split any unspecified folder into 70% train / 15% val / 15% test
        if u_files:
            n = len(u_files)
            if n >= 3:
                n_train = max(1, int(round(n * 0.70)))
                rem = n - n_train
                n_val = max(1, rem // 2) if rem >= 2 else rem
                t_files.extend(u_files[:n_train])
                v_files.extend(u_files[n_train : n_train + n_val])
                te_files.extend(u_files[n_train + n_val :])
            elif n == 2:
                t_files.append(u_files[0])
                te_files.append(u_files[1])
            else:
                t_files.append(u_files[0])

        # If a dataset has train/valid but no explicit test/, split valid/ stratified
        if v_files and not te_files:
            if max_eval_per_class and max_eval_per_class > 0:
                v_files = v_files[:max_eval_per_class]
            split_idx = max(1, int(round(len(v_files) * (1.0 - test_ratio_of_valid))))
            if split_idx >= len(v_files) and len(v_files) > 1:
                split_idx = len(v_files) - 1
            te_files = v_files[split_idx:]
            v_files = v_files[:split_idx]
        elif not v_files and not te_files and len(t_files) >= 3:
            # Train-only folder: carve out 15% val / 15% test
            n = len(t_files)
            n_train = max(1, int(round(n * 0.70)))
            rem = n - n_train
            n_val = max(1, rem // 2) if rem >= 2 else rem
            v_files = t_files[n_train : n_train + n_val]
            te_files = t_files[n_train + n_val :]
            t_files = t_files[:n_train]

        if max_train_per_class and max_train_per_class > 0:
            t_files = t_files[:max_train_per_class]
        if max_eval_per_class and max_eval_per_class > 0:
            half = max(1, max_eval_per_class // 2)
            v_files = v_files[:half]
            te_files = te_files[:half]

        train_items.extend((p, idx) for p in t_files)
        val_items.extend((p, idx) for p in v_files)
        test_items.extend((p, idx) for p in te_files)

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    rng.shuffle(test_items)

    return {
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "crops": info["crops"],
        "fingerprint": info["fingerprint"],
        "seed": seed,
        "train": train_items,
        "val": val_items,
        "test": test_items,
        "skipped_duplicates": info["skipped_duplicates"],
    }


def save_dataset_state(path: Path, summary: Dict[str, Any]) -> None:
    """Persist the fingerprint and summary of the dataset that produced the active model."""
    compact = {
        "fingerprint": summary["fingerprint"],
        "total_images": summary["total_images"],
        "num_classes": summary["num_classes"],
        "crops": summary["crops"],
        "skipped_duplicates_count": len(summary.get("skipped_duplicates", [])),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(compact, indent=2), encoding="utf-8")


def load_dataset_state(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
