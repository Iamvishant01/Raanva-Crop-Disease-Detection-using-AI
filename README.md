# RAANVA — AI-Powered Crop Disease Detection & Environmental Risk Advisor

**RAANVA** helps farmers detect tomato leaf diseases from a plant photo and combine that diagnosis with local weather, rainfall history, upcoming forecast, estimated soil moisture, environmental disease risk rules, and AI-generated agricultural advisories (English & Marathi).

---

## Key Features

1. **Real Trained ML Model (`TensorFlow / Keras` MobileNetV2)**
   - Trained on the full **22,930-image** Tomato subset of the PlantVillage Augmented dataset (`10` classes: `9` diseases + `Tomato___healthy`).
   - Strict stratified **Train / Validation / Test** splits with zero dataset file duplication.
   - Real Keras data augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`).
   - Saves unified `.keras` inference model, `class_labels.json`, `evaluation_metrics.json`, `confusion_matrix.png`, and `training_history.png`.
2. **Image Upload & Mobile Camera Capture**
   - Supports desktop drag-and-drop/file upload and mobile camera capture (`capture="environment"`).
   - Returns primary prediction, softmax confidence, and alternative candidate matches.
3. **Location & Open-Meteo Weather Integration**
   - Browser GPS geolocation plus manual village/city/district search via Open-Meteo Geocoding API (no API key needed).
   - Retrieves current temperature, relative humidity, wind speed, precipitation, past **24h** & **7-day** rainfall totals, upcoming forecast, precipitation probability, and FAO evapotranspiration (ET₀).
   - Computes **time since last recorded rainfall** and **estimated time remaining until next forecast rainfall** (explicitly `None` when not present in the data window).
4. **Transparent Soil Condition Estimation**
   - Rule-based classification into **Dry**, **Moderately moist**, **Wet**, or **Excessively wet**.
   - Clearly labeled as a **weather-based estimate — not a physical soil sensor reading**.
   - Accepts optional manual soil type, observed moisture, and irrigation notes.
5. **Environmental Disease Risk Analysis**
   - Strictly separates **confirmed image-based detection** from **potential future environmental risks**.
   - Qualitative tiers (`Low` / `Moderate` / `High`) driven by agronomic temperature/humidity/rain/soil thresholds — **no fabricated risk percentages**.
6. **Official Google GenAI SDK (`google-genai`) Integration**
   - Sends ML prediction, confidence, crop type, weather, rainfall, estimated soil condition, and risk rules to Gemini.
   - Gemini is strictly instructed **not** to override or fabricate image-based classifications.
   - Gracefully falls back to a grounded local agronomic guide (clearly labeled) if `GEMINI_API_KEY` is not yet configured.
7. **Modern, Mobile-First Bilingual Frontend (`English` & `मराठी`)**
   - Responsive farmer-friendly interface with live SVG rainfall forecast chart, 5-day forecast strip, and a **Model Metrics** modal displaying real test-split evaluation plots.

---

## Verified Model Evaluation Results (Held-Out Test Split)

Trained with `MobileNetV2 (alpha=0.5, 128×128, ImageNet transfer learning)` + 1 full Keras augmentation pass (`36,690` effective training feature vectors, `2,292` validation images, `2,293` strictly held-out test images, duration `881.4s` on CPU):

| Metric | Value |
| --- | --- |
| **Test Accuracy** | **93.94%** |
| **Weighted Precision** | **94.00%** |
| **Weighted Recall** | **93.94%** |
| **Weighted F1-Score** | **93.94%** |
| **Macro F1-Score** | **93.86%** |

Artifacts saved in `backend/model/`:
- `raanva_tomato_mobilenetv2.keras`
- `class_labels.json`
- `evaluation_metrics.json`
- `confusion_matrix.png`
- `training_history.png`

---

## Dataset Structure Notes

- Source directory: `dataset/Tomato/New Plant Diseases Dataset(Augmented)/`
- Outer `train/`: **18,345** `.jpg` images (10 classes)
- Outer `valid/`: **4,585** `.jpg` images (10 classes, split 50/50 stratified into **2,292** val + **2,293** test)
- Note: An identical nested duplicate directory (`.../New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/`) was detected during inspection. It is kept untouched on disk and strictly excluded from training/evaluation.

---

## Project Structure

```
.
├── frontend/
│   ├── index.html          # Mobile-first RAANVA UI
│   ├── styles.css          # Responsive earthy green styling
│   ├── app.js              # API, GPS, charts, modal controller
│   └── i18n.js             # English & Marathi translations
├── backend/
│   ├── main.py             # FastAPI app & endpoints
│   ├── config.py           # Paths & environment settings
│   ├── model/              # Saved model, labels, metrics & plots
│   ├── training/
│   │   ├── inspect_dataset.py
│   │   ├── preprocessing.py
│   │   └── train_model.py
│   ├── services/
│   │   ├── predictor.py    # Reusable ML inference service
│   │   └── gemini_service.py # Official google-genai SDK integration
│   ├── weather/
│   │   ├── weather_service.py
│   │   └── rainfall_analysis.py
│   └── disease_analysis/
│       ├── soil_estimation.py
│       ├── knowledge_base.py
│       └── risk_analysis.py
├── dataset/                # Original dataset (intact)
├── .env.example
├── requirements.txt
└── README.md
```

---

## Installation & Setup (Windows PowerShell)

make sure you download dataset and setup inside folder names " dataset " and create .venv virtual env

1. **Create and activate virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure Gemini API key (optional for live AI reports)**
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` and add your key from Google AI Studio (`https://aistudio.google.com/apikey`):
   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```
   *If `GEMINI_API_KEY` is blank, RAANVA still works fully and shows a grounded local agronomic fallback report clearly labeled as fallback.*

3. **(Optional) Inspect dataset or re-train the model**
   ```powershell
   .\.venv\Scripts\python.exe -m backend.training.inspect_dataset
   .\.venv\Scripts\python.exe -m backend.training.train_model --alpha 0.5 --img-size 128 --batch-size 32 --aug-passes 1 --epochs 25
   ```
   *(On machines with a GPU, you can pass `--alpha 1.0 --img-size 224 --mode end_to_end --finetune-epochs 5`.)*

4. **Run the RAANVA application**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```
   Open **http://localhost:8000** in your browser (or your PC's LAN IP from a phone on the same Wi-Fi).

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Service status, ML model readiness, Gemini configuration & auto-trainer status |
| `GET` | `/api/model-info` | Trained model metadata, classes, and test-split evaluation metrics |
| `GET` | `/api/model-artifacts/{name}` | Serves `confusion_matrix.png` or `training_history.png` |
| `GET` | `/api/training/status` | Live dataset watcher state, fingerprint, detected crops/classes & last training log |
| `POST` | `/api/training/check` | Scan `dataset/` immediately and retrain in background if changed (`?force=true` to force) |
| `POST` | `/api/training/config` | Enable or disable automatic dataset-triggered retraining (`{"enabled": true}`) |
| `GET` | `/api/geocode?q=Nashik` | Geocodes a location name via Open-Meteo |
| `GET` | `/api/weather?lat=...&lon=...` | Live weather, 24h/7d rainfall history, forecast & rain timing |
| `POST` | `/api/predict` | Image upload → disease prediction, confidence & alternatives |
| `POST` | `/api/analyze` | Full pipeline: ML prediction + weather + rainfall + soil + risk + AI report |

## Automatic Retraining on New Datasets

RAANVA automatically watches the `dataset/` directory whenever the FastAPI server is running (or standalone via `.\.venv\Scripts\python.exe -m backend.training.auto_trainer`):

1. Drop new images into existing class folders **or** add a new crop folder (e.g., `dataset/Potato/Early_blight/*.jpg` or `dataset/Potato/train|valid/<class>/*.jpg`).
2. `dataset_discovery.py` skips duplicate nested archives automatically and computes a fast SHA-256 fingerprint across class paths, counts, file sizes, and mtimes.
3. After a **15-second debounce** quiet period (so copying finishes cleanly), `auto_trainer.py` launches `python -m backend.training.train_model --auto-discover` in a background subprocess.
4. Once training & evaluation finish, the new `.keras` model is **atomically swapped** (`os.replace`) and **hot-reloaded** into the live API — and the frontend crop dropdown automatically shows the new crop(s)!
5. If a retrain fails, the previous working model stays live and the error is shown under **Model Metrics**.

> **Note:** On older CPUs without AVX2 (such as Intel Ivy Bridge), `backend/services/predictor.py` and `backend/training/train_model.py` automatically set `TF_ENABLE_ONEDNN_OPTS=0`, which dramatically improves inference and training speed while maintaining exact model output.
