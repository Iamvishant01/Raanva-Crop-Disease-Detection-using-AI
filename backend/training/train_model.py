"""Train and evaluate a MobileNetV2 transfer learning model for RAANVA.

Uses TensorFlow/Keras MobileNetV2 pretrained on ImageNet with:
- Stratified train / validation / test splits (zero dataset duplication)
- Real image augmentation (flips, random rotation, zoom, brightness/contrast)
- Full evaluation on the strictly held-out test split:
  accuracy, weighted/macro precision, recall, F1-score, per-class report,
  and saved confusion matrix + training curve plots.
- Exported unified `.keras` model (including preprocessing graph-compatibility)
  and `class_labels.json` metadata consumed by the FastAPI predictor service.

Usage:
  python -m backend.training.train_model --img-size 160 --batch-size 32 --epochs 12
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

# Reduce noisy TensorFlow C++ info logs and avoid slow oneDNN fallback on CPUs without AVX2
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from backend.config import (
    DATASET_DIR,
    DATASET_STATE_PATH,
    TRAIN_DIR,
    VALID_DIR,
    MODEL_DIR,
    MODEL_PATH,
    LABELS_PATH,
    METRICS_PATH,
    CONFUSION_MATRIX_PATH,
    TRAINING_HISTORY_PATH,
    SPLIT_MANIFEST_PATH,
)
from backend.training.dataset_discovery import (
    build_universal_stratified_splits,
    discover_datasets,
    save_dataset_state,
)
from backend.training.inspect_dataset import format_class_name, inspect_dataset
from backend.training.preprocessing import build_stratified_splits


def _decode_and_resize(path: tf.Tensor, label: tf.Tensor, img_size: Tuple[int, int]):
    img_bytes = tf.io.read_file(path)
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, img_size, method="bilinear")
    img = tf.cast(img, tf.float32)
    # Match preprocess_image_bytes: scale [0, 255] -> [-1.0, 1.0]
    img = (img / 127.5) - 1.0
    return img, label


def build_tf_dataset(
    items: List[Tuple[str, int]],
    img_size: Tuple[int, int],
    batch_size: int,
    shuffle: bool = False,
    seed: int = 42,
    augment: bool = False,
) -> tf.data.Dataset:
    paths = [p for p, _ in items]
    labels = [y for _, y in items]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(items), 4096), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(
        lambda p, y: _decode_and_resize(p, y, img_size),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    if augment:
        aug_layer = keras.Sequential(
            [
                layers.RandomFlip("horizontal_and_vertical"),
                layers.RandomRotation(0.15),
                layers.RandomZoom(0.15),
                layers.RandomContrast(0.15),
            ],
            name="data_augmentation",
        )
        ds = ds.batch(batch_size)
        ds = ds.map(
            lambda x, y: (tf.clip_by_value(aug_layer(x, training=True), -1.0, 1.0), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        ds = ds.batch(batch_size)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_mobilenetv2_classifier(
    num_classes: int,
    img_size: Tuple[int, int],
    dropout_rate: float = 0.25,
    alpha: float = 1.0,
) -> Tuple[keras.Model, keras.Model]:
    base_model = keras.applications.MobileNetV2(
        input_shape=(img_size[0], img_size[1], 3),
        alpha=alpha,
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(img_size[0], img_size[1], 3), name="leaf_image")
    x = base_model(inputs, training=False)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="disease_probabilities")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="RAANVA_Tomato_MobileNetV2")
    return model, base_model


def plot_training_history(history_dict: dict, out_path: Path) -> None:
    epochs = range(1, len(history_dict["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(epochs, history_dict["accuracy"], label="Train Accuracy", linewidth=2)
    axes[0].plot(epochs, history_dict["val_accuracy"], label="Val Accuracy", linewidth=2)
    axes[0].set_title("Training & Validation Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history_dict["loss"], label="Train Loss", linewidth=2)
    axes[1].plot(epochs, history_dict["val_loss"], label="Val Loss", linewidth=2)
    axes[1].set_title("Training & Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_labels: List[str], out_path: Path) -> None:
    short_labels = [format_class_name(c).replace("Tomato - ", "") for c in class_labels]
    fig, ax = plt.subplots(figsize=(10.5, 9))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(short_labels)),
        yticks=np.arange(len(short_labels)),
        xticklabels=short_labels,
        yticklabels=short_labels,
        title="RAANVA Test Set Confusion Matrix (Tomato Diseases)",
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor", fontsize=9)
    plt.setp(ax.get_yticklabels(), fontsize=9)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]:d}",
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def extract_features(
    base_model: keras.Model,
    items: List[Tuple[str, int]],
    img_size: Tuple[int, int],
    batch_size: int,
    augment: bool = False,
    seed: int = 42,
    tag: str = "split",
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract frozen MobileNetV2 embeddings in a single fast pass."""
    t0 = time.time()
    ds = build_tf_dataset(
        items,
        img_size=img_size,
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
        augment=augment,
    )
    features_list = []
    labels_list = []
    total = len(items)
    seen = 0
    infer_fn = tf.function(lambda x: base_model(x, training=False))
    for batch_x, batch_y in ds:
        feats = infer_fn(batch_x).numpy()
        features_list.append(feats)
        labels_list.append(batch_y.numpy())
        seen += len(batch_y)
        if seen % (batch_size * 25) == 0 or seen == total:
            elapsed = time.time() - t0
            print(f"  [{tag}] extracted {seen}/{total} images ({elapsed:.1f}s, {seen/max(elapsed,0.1):.1f} img/s)", flush=True)
    return np.concatenate(features_list, axis=0), np.concatenate(labels_list, axis=0)


def train_and_evaluate(
    img_size: int = 128,
    alpha: float = 1.0,
    batch_size: int = 32,
    head_epochs: int = 25,
    finetune_epochs: int = 0,
    max_train_per_class: int = 0,
    max_eval_per_class: int = 0,
    aug_passes: int = 1,
    seed: int = 42,
    mode: str = "cached_transfer",
    auto_discover: bool = False,
) -> dict:
    """Train MobileNetV2 transfer learning model and evaluate on held-out test split.

    Modes:
    - 'cached_transfer' (default, CPU-optimized): Extracts MobileNetV2 ImageNet
      features for original + augmented passes across the dataset, trains a
      regularized classification head (with optional Dropout/Dense/EarlyStopping),
      optionally fine-tunes upper MobileNetV2 layers end-to-end, and exports a
      single unified end-to-end `.keras` inference model.
    - 'end_to_end': Runs full MobileNetV2 forward/backward passes every epoch
      (recommended when a GPU is available).
    """
    tf.keras.utils.set_random_seed(seed)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    target_size = (img_size, img_size)

    print("=== Phase 1: Inspecting dataset ===", flush=True)
    discovered_summary = discover_datasets(DATASET_DIR, include_file_paths=False)
    if not auto_discover:
        inspect_dataset(verify_images=False, save_report=True)

    print("=== Phase 2: Building stratified train / val / test splits ===", flush=True)
    if auto_discover:
        splits = build_universal_stratified_splits(
            dataset_root=DATASET_DIR,
            seed=seed,
            test_ratio_of_valid=0.5,
            max_train_per_class=max_train_per_class,
            max_eval_per_class=max_eval_per_class,
        )
    else:
        splits = build_stratified_splits(
            train_dir=TRAIN_DIR,
            valid_dir=VALID_DIR,
            seed=seed,
            test_ratio_of_valid=0.5,
            max_train_per_class=max_train_per_class,
            max_eval_per_class=max_eval_per_class,
        )
    class_names = splits["class_names"]
    num_classes = len(class_names)
    print(
        f"Classes: {num_classes} | Train: {len(splits['train'])} | "
        f"Val: {len(splits['val'])} | Test: {len(splits['test'])}",
        flush=True,
    )

    SPLIT_MANIFEST_PATH.write_text(
        json.dumps(
            {
                "seed": seed,
                "img_size": list(target_size),
                "train_count": len(splits["train"]),
                "val_count": len(splits["val"]),
                "test_count": len(splits["test"]),
                "max_train_per_class": max_train_per_class,
                "max_eval_per_class": max_eval_per_class,
                "class_names": class_names,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    train_start = time.time()
    print(f"=== Phase 3: Building MobileNetV2 model (alpha={alpha}, mode={mode}, img_size={img_size}) ===", flush=True)
    model, base_model = build_mobilenetv2_classifier(num_classes=num_classes, img_size=target_size, alpha=alpha)

    combined_history = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}

    if mode == "cached_transfer":
        print("Extracting ImageNet MobileNetV2 features for training, augmented, val & test splits...", flush=True)
        X_train_list = []
        y_train_list = []

        X_orig, y_orig = extract_features(
            base_model, splits["train"], target_size, batch_size, augment=False, seed=seed, tag="train-orig"
        )
        X_train_list.append(X_orig)
        y_train_list.append(y_orig)

        for ap in range(aug_passes):
            X_aug, y_aug = extract_features(
                base_model, splits["train"], target_size, batch_size, augment=True, seed=seed + ap + 1, tag=f"train-aug{ap+1}"
            )
            X_train_list.append(X_aug)
            y_train_list.append(y_aug)

        X_train = np.concatenate(X_train_list, axis=0)
        y_train = np.concatenate(y_train_list, axis=0)

        X_val, y_val = extract_features(
            base_model, splits["val"], target_size, batch_size, augment=False, seed=seed, tag="val"
        )
        X_test, y_test = extract_features(
            base_model, splits["test"], target_size, batch_size, augment=False, seed=seed, tag="test"
        )

        # Build fast trainable classification head matching the unified model's head
        feat_dim = X_train.shape[1]
        head_inputs = keras.Input(shape=(feat_dim,), name="mobilenetv2_features")
        hx = layers.Dropout(0.30, name="head_dropout_1")(head_inputs)
        hx = layers.Dense(256, activation="relu", name="head_dense")(hx)
        hx = layers.BatchNormalization(name="head_bn")(hx)
        hx = layers.Dropout(0.25, name="head_dropout_2")(hx)
        head_outputs = layers.Dense(num_classes, activation="softmax", name="disease_probabilities")(hx)
        head_model = keras.Model(head_inputs, head_outputs, name="raanva_head")

        head_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=6, restore_best_weights=True, verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1
            ),
        ]

        print(f"Training classification head on {X_train.shape[0]} feature vectors...", flush=True)
        hist = head_model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=head_epochs,
            batch_size=64,
            callbacks=callbacks,
            verbose=2,
        )
        for k in combined_history:
            combined_history[k].extend([float(v) for v in hist.history[k]])

        # Assemble unified end-to-end inference model: image -> MobileNetV2 -> trained head
        inputs = keras.Input(shape=(img_size, img_size, 3), name="leaf_image")
        feats = base_model(inputs, training=False)
        outputs = head_model(feats)
        model = keras.Model(inputs=inputs, outputs=outputs, name="RAANVA_Tomato_MobileNetV2")

        # Optional end-to-end fine-tuning of upper MobileNetV2 layers
        if finetune_epochs > 0:
            print(f"Fine-tuning top MobileNetV2 layers for {finetune_epochs} epochs...", flush=True)
            base_model.trainable = True
            for layer in base_model.layers[:-25]:
                layer.trainable = False
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=1e-4),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            train_ds = build_tf_dataset(splits["train"], target_size, batch_size, shuffle=True, seed=seed, augment=True)
            val_ds = build_tf_dataset(splits["val"], target_size, batch_size, shuffle=False, seed=seed, augment=False)
            ft_hist = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=finetune_epochs,
                callbacks=[
                    keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True, verbose=1)
                ],
                verbose=2,
            )
            for k in combined_history:
                combined_history[k].extend([float(v) for v in ft_hist.history[k]])

            print("=== Phase 4: Evaluating fine-tuned model on held-out test split ===", flush=True)
            test_ds = build_tf_dataset(splits["test"], target_size, batch_size, shuffle=False, seed=seed, augment=False)
            y_prob = model.predict(test_ds, verbose=0)
            y_pred = np.argmax(y_prob, axis=1)
        else:
            print("=== Phase 4: Evaluating unified model on held-out test split ===", flush=True)
            y_prob = head_model.predict(X_test, verbose=0)
            y_pred = np.argmax(y_prob, axis=1)

            # Sanity-check end-to-end model matches head output on a tiny sample
            sample_ds = build_tf_dataset(splits["test"][:8], target_size, 8, shuffle=False)
            e2e_probs = model.predict(sample_ds, verbose=0)
            max_diff = float(np.max(np.abs(e2e_probs - y_prob[:8])))
            print(f"Unified end-to-end sanity check max probability diff: {max_diff:.2e}", flush=True)
    else:
        # Full end-to-end training path (for GPU environments)
        train_ds = build_tf_dataset(splits["train"], target_size, batch_size, shuffle=True, seed=seed, augment=True)
        val_ds = build_tf_dataset(splits["val"], target_size, batch_size, shuffle=False, seed=seed, augment=False)
        test_ds = build_tf_dataset(splits["test"], target_size, batch_size, shuffle=False, seed=seed, augment=False)

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        hist = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=head_epochs,
            callbacks=[
                keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1)
            ],
            verbose=2,
        )
        for k in combined_history:
            combined_history[k].extend([float(v) for v in hist.history[k]])

        y_test = np.array([y for _, y in splits["test"]], dtype=np.int64)
        y_prob = model.predict(test_ds, verbose=0)
        y_pred = np.argmax(y_prob, axis=1)

    total_time_s = round(time.time() - train_start, 2)

    acc = float(accuracy_score(y_test, y_pred))
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    report_dict = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    print("\n=== HELD-OUT TEST SET METRICS ===")
    print(f"Accuracy          : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Weighted Precision: {prec_w:.4f}")
    print(f"Weighted Recall   : {rec_w:.4f}")
    print(f"Weighted F1-Score : {f1_w:.4f}")
    print(f"Macro F1-Score    : {f1_m:.4f}")
    print(f"Training duration : {total_time_s:.1f}s")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=4, zero_division=0))

    # Save model atomically so a live server never reads a half-written file
    print(f"=== Phase 5: Saving artifacts to {MODEL_DIR} ===", flush=True)
    tmp_model_path = MODEL_PATH.with_name(f"{MODEL_PATH.stem}.tmp{MODEL_PATH.suffix}")
    model.save(tmp_model_path)
    os.replace(tmp_model_path, MODEL_PATH)

    labels_payload = {
        "model_architecture": f"MobileNetV2 (alpha={alpha}, ImageNet transfer learning)",
        "model_file": MODEL_PATH.name,
        "image_size": [img_size, img_size],
        "alpha": alpha,
        "preprocessing": "rgb_scale_minus1_to_1",
        "num_classes": num_classes,
        "crops": sorted({format_class_name(n).split(" - ", 1)[0] for n in class_names}),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "classes": [
            {
                "index": i,
                "raw_label": name,
                "display_name": format_class_name(name),
                "crop": format_class_name(name).split(" - ", 1)[0],
                "is_healthy": "healthy" in name.lower(),
            }
            for i, name in enumerate(class_names)
        ],
    }
    LABELS_PATH.write_text(json.dumps(labels_payload, indent=2), encoding="utf-8")

    # Persist dataset fingerprint state for the auto-trainer watcher
    save_dataset_state(DATASET_STATE_PATH, discovered_summary)

    plot_training_history(combined_history, TRAINING_HISTORY_PATH)
    plot_confusion_matrix(cm, class_names, CONFUSION_MATRIX_PATH)

    metrics_payload = {
        "model_architecture": f"MobileNetV2 (alpha={alpha}, ImageNet transfer learning)",
        "training_mode": mode,
        "image_size": [img_size, img_size],
        "alpha": alpha,
        "augmentation_passes": aug_passes,
        "epochs_completed": len(combined_history["loss"]),
        "finetune_epochs": finetune_epochs,
        "training_duration_seconds": total_time_s,
        "dataset_splits": {
            "train_images": len(splits["train"]),
            "train_effective_vectors": len(splits["train"]) * (1 + aug_passes) if mode == "cached_transfer" else len(splits["train"]),
            "validation_images": len(splits["val"]),
            "test_images": len(splits["test"]),
            "seed": seed,
        },
        "test_metrics": {
            "accuracy": round(acc, 6),
            "precision_weighted": round(float(prec_w), 6),
            "recall_weighted": round(float(rec_w), 6),
            "f1_weighted": round(float(f1_w), 6),
            "precision_macro": round(float(prec_m), 6),
            "recall_macro": round(float(rec_m), 6),
            "f1_macro": round(float(f1_m), 6),
        },
        "per_class_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "history": combined_history,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"Saved model            : {MODEL_PATH}")
    print(f"Saved labels           : {LABELS_PATH}")
    print(f"Saved metrics          : {METRICS_PATH}")
    print(f"Saved confusion matrix : {CONFUSION_MATRIX_PATH}")
    print(f"Saved training history : {TRAINING_HISTORY_PATH}")
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RAANVA MobileNetV2 Tomato Disease Classifier")
    parser.add_argument("--img-size", type=int, default=128, help="Input square image size (default: 128)")
    parser.add_argument("--alpha", type=float, default=1.0, help="MobileNetV2 width multiplier (0.35, 0.5, 0.75, 1.0)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--epochs", type=int, default=25, help="Max head training epochs (default: 25)")
    parser.add_argument("--finetune-epochs", type=int, default=0, help="Optional fine-tuning epochs (default: 0)")
    parser.add_argument("--max-train-per-class", type=int, default=0, help="Limit train images per class (0=all)")
    parser.add_argument("--max-eval-per-class", type=int, default=0, help="Limit valid+test images per class (0=all)")
    parser.add_argument("--aug-passes", type=int, default=1, help="Number of augmented passes for cached transfer (default: 1)")
    parser.add_argument("--mode", choices=["cached_transfer", "end_to_end"], default="cached_transfer")
    parser.add_argument("--auto-discover", action="store_true", help="Discover all datasets/crops under dataset/")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_and_evaluate(
        img_size=args.img_size,
        alpha=args.alpha,
        batch_size=args.batch_size,
        head_epochs=args.epochs,
        finetune_epochs=args.finetune_epochs,
        max_train_per_class=args.max_train_per_class,
        max_eval_per_class=args.max_eval_per_class,
        aug_passes=args.aug_passes,
        seed=args.seed,
        mode=args.mode,
        auto_discover=args.auto_discover,
    )


if __name__ == "__main__":
    main()
