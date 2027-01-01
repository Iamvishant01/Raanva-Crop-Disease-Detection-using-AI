"""Automatic dataset watcher and safe background retraining service for RAANVA.

Monitors `dataset/` for newly added/updated crop or disease datasets, waits for
a debounce quiet period (so large folder copies finish before training starts),
runs `backend.training.train_model` in a separate Python subprocess so live API
requests stay responsive, and atomically swaps + hot-reloads the model once
training and evaluation succeed.

Can run embedded inside FastAPI (default) OR standalone:
  python -m backend.training.auto_trainer
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from backend.config import (
    AUTO_TRAIN_DEBOUNCE_SECONDS,
    AUTO_TRAIN_ENABLED,
    AUTO_TRAIN_POLL_SECONDS,
    BASE_DIR,
    DATASET_DIR,
    DATASET_STATE_PATH,
    MODEL_DIR,
)
from backend.training.dataset_discovery import (
    discover_datasets,
    load_dataset_state,
    save_dataset_state,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AutoTrainerService:
    """Thread-safe dataset change watcher and background retraining coordinator."""

    def __init__(
        self,
        dataset_dir: Path = DATASET_DIR,
        state_path: Path = DATASET_STATE_PATH,
        enabled: bool = AUTO_TRAIN_ENABLED,
        poll_seconds: float = AUTO_TRAIN_POLL_SECONDS,
        debounce_seconds: float = AUTO_TRAIN_DEBOUNCE_SECONDS,
        on_model_updated: Optional[Callable[[], None]] = None,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.state_path = Path(state_path)
        self.enabled = bool(enabled)
        self.poll_seconds = float(poll_seconds)
        self.debounce_seconds = float(debounce_seconds)
        self.on_model_updated = on_model_updated

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._watcher_thread: Optional[threading.Thread] = None
        self._train_thread: Optional[threading.Thread] = None

        # Pending change debounce tracking
        self._pending_fingerprint: Optional[str] = None
        self._pending_since: Optional[float] = None

        # Live observable status
        self._state: Dict[str, Any] = {
            "watcher_running": False,
            "is_training": False,
            "phase": "idle",  # idle | waiting_for_copy_to_finish | training | error
            "last_check_utc": None,
            "last_train_started_utc": None,
            "last_train_finished_utc": None,
            "last_train_status": None,  # success | failed | None
            "last_train_message": None,
            "last_log_line": None,
            "last_error": None,
            "trained_fingerprint": None,
            "current_fingerprint": None,
            "current_total_images": 0,
            "current_num_classes": 0,
            "current_crops": [],
            "change_detected": False,
        }

        saved = load_dataset_state(self.state_path)
        if saved:
            self._state["trained_fingerprint"] = saved.get("fingerprint")

    def start(self) -> None:
        with self._lock:
            if self._watcher_thread and self._watcher_thread.is_alive():
                return
            self._stop_event.clear()
            self._state["watcher_running"] = True
            self._watcher_thread = threading.Thread(
                target=self._watch_loop,
                name="raanva-dataset-watcher",
                daemon=True,
            )
            self._watcher_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._state["watcher_running"] = False

    def set_enabled(self, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            self.enabled = bool(enabled)
            if not self.enabled and self._state["phase"] == "waiting_for_copy_to_finish":
                self._state["phase"] = "idle"
                self._pending_fingerprint = None
                self._pending_since = None
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                **self._state,
                "auto_train_enabled": self.enabled,
                "poll_seconds": self.poll_seconds,
                "debounce_seconds": self.debounce_seconds,
                "dataset_dir": str(self.dataset_dir),
            }

    def scan_once(self) -> Dict[str, Any]:
        """Scan `dataset/` and compare its fingerprint with the trained model state."""
        summary = discover_datasets(self.dataset_dir, include_file_paths=False)
        saved = load_dataset_state(self.state_path)
        trained_fp = saved.get("fingerprint") if saved else None
        changed = bool(summary["exists"] and summary["num_classes"] >= 2 and summary["fingerprint"] != trained_fp)

        with self._lock:
            self._state["last_check_utc"] = _utc_now()
            self._state["trained_fingerprint"] = trained_fp
            self._state["current_fingerprint"] = summary["fingerprint"]
            self._state["current_total_images"] = summary["total_images"]
            self._state["current_num_classes"] = summary["num_classes"]
            self._state["current_crops"] = summary["crops"]
            self._state["change_detected"] = changed

        return {"summary": summary, "trained_fingerprint": trained_fp, "changed": changed}

    def trigger_training(self, force: bool = False, reason: str = "manual") -> Dict[str, Any]:
        """Start background retraining if dataset changed (or force=True)."""
        scan = self.scan_once()
        summary = scan["summary"]
        if summary["num_classes"] < 2:
            return {
                "started": False,
                "reason": f"Need at least 2 classes in {self.dataset_dir}; found {summary['num_classes']}.",
                "status": self.get_status(),
            }
        if not force and not scan["changed"]:
            return {
                "started": False,
                "reason": "Dataset has not changed since the last trained model.",
                "status": self.get_status(),
            }

        with self._lock:
            if self._state["is_training"]:
                return {
                    "started": False,
                    "reason": "A training job is already running.",
                    "status": self.get_status(),
                }
            self._pending_fingerprint = None
            self._pending_since = None
            self._state["is_training"] = True
            self._state["phase"] = "training"
            self._state["last_train_started_utc"] = _utc_now()
            self._state["last_error"] = None
            self._state["last_train_message"] = f"Retraining started ({reason}) on {summary['total_images']} images / {summary['num_classes']} classes."
            self._train_thread = threading.Thread(
                target=self._run_training_subprocess,
                args=(summary, reason),
                name="raanva-auto-retrainer",
                daemon=True,
            )
            self._train_thread.start()

        return {"started": True, "reason": f"Started retraining ({reason}).", "status": self.get_status()}

    def _run_training_subprocess(self, summary: Dict[str, Any], reason: str) -> None:
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "backend.training.train_model",
            "--auto-discover",
            "--alpha", "0.5",
            "--img-size", "128",
            "--batch-size", "32",
            "--aug-passes", "1",
            "--epochs", "25",
        ]
        env = os.environ.copy()
        env.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

        log_path = MODEL_DIR / "auto_train.log"
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        last_line = ""

        try:
            with open(log_path, "w", encoding="utf-8") as log_file:
                log_file.write(f"[{_utc_now()}] Starting RAANVA auto-train ({reason}): {' '.join(cmd)}\n")
                log_file.flush()
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(BASE_DIR),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    clean = line.strip()
                    log_file.write(line)
                    log_file.flush()
                    if clean:
                        last_line = clean
                        with self._lock:
                            self._state["last_log_line"] = clean[:220]
                rc = proc.wait()

            if rc == 0:
                # Re-scan to capture the exact trained fingerprint & save state
                refreshed = discover_datasets(self.dataset_dir, include_file_paths=False)
                save_dataset_state(self.state_path, refreshed)
                if self.on_model_updated is not None:
                    self.on_model_updated()
                with self._lock:
                    self._state["is_training"] = False
                    self._state["phase"] = "idle"
                    self._state["last_train_finished_utc"] = _utc_now()
                    self._state["last_train_status"] = "success"
                    self._state["last_train_message"] = (
                        f"Model retrained & hot-reloaded on {refreshed['total_images']} images across "
                        f"{refreshed['num_classes']} classes ({', '.join(refreshed['crops'])})."
                    )
                    self._state["trained_fingerprint"] = refreshed["fingerprint"]
                    self._state["current_fingerprint"] = refreshed["fingerprint"]
                    self._state["change_detected"] = False
            else:
                with self._lock:
                    self._state["is_training"] = False
                    self._state["phase"] = "error"
                    self._state["last_train_finished_utc"] = _utc_now()
                    self._state["last_train_status"] = "failed"
                    self._state["last_error"] = f"Training subprocess exited with code {rc}. Last line: {last_line}"
                    self._state["last_train_message"] = "Auto-retraining failed; previous working model remains active."
        except Exception as exc:
            with self._lock:
                self._state["is_training"] = False
                self._state["phase"] = "error"
                self._state["last_train_finished_utc"] = _utc_now()
                self._state["last_train_status"] = "failed"
                self._state["last_error"] = f"{type(exc).__name__}: {exc}"
                self._state["last_train_message"] = "Auto-retraining crashed; previous working model remains active."

    def _watch_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                scan = self.scan_once()
                with self._lock:
                    is_training = self._state["is_training"]
                    enabled = self.enabled

                if enabled and not is_training and scan["changed"]:
                    fp = scan["summary"]["fingerprint"]
                    now = time.monotonic()
                    if self._pending_fingerprint != fp:
                        # New change seen; wait debounce_seconds for copy/download to settle
                        self._pending_fingerprint = fp
                        self._pending_since = now
                        with self._lock:
                            self._state["phase"] = "waiting_for_copy_to_finish"
                            self._state["last_train_message"] = (
                                f"New dataset change detected ({scan['summary']['total_images']} images, "
                                f"{scan['summary']['num_classes']} classes). Waiting {int(self.debounce_seconds)}s "
                                "to ensure all files finish copying before retraining..."
                            )
                    elif self._pending_since is not None and (now - self._pending_since) >= self.debounce_seconds:
                        self.trigger_training(force=False, reason="auto_watcher")
                elif not scan["changed"] and not is_training:
                    self._pending_fingerprint = None
                    self._pending_since = None
                    with self._lock:
                        if self._state["phase"] == "waiting_for_copy_to_finish":
                            self._state["phase"] = "idle"
            except Exception as exc:
                with self._lock:
                    self._state["last_error"] = f"Watcher scan error: {type(exc).__name__}: {exc}"

            self._stop_event.wait(self.poll_seconds)


if __name__ == "__main__":
    print(f"Starting standalone RAANVA dataset watcher on: {DATASET_DIR}", flush=True)
    svc = AutoTrainerService(enabled=True)
    svc.start()
    try:
        while True:
            st = svc.get_status()
            print(
                f"[{st['last_check_utc']}] phase={st['phase']} imgs={st['current_total_images']} "
                f"classes={st['current_num_classes']} changed={st['change_detected']} "
                f"msg={st['last_train_message'] or ''}",
                flush=True,
            )
            time.sleep(10)
    except KeyboardInterrupt:
        svc.stop()
        print("Watcher stopped.", flush=True)
