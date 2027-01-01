"""Official Google GenAI SDK (google-genai) integration for RAANVA reports.

Uses the trained ML model prediction as the PRIMARY, authoritative disease
classification. Gemini is explicitly instructed NOT to invent or override
disease classifications.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

from backend.config import GEMINI_MODEL
from backend.disease_analysis.knowledge_base import TOMATO_DISEASE_KB


def _get_api_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()


def _build_fallback_report(
    prediction: Dict[str, Any],
    crop_type: str,
    weather: Dict[str, Any],
    soil: Dict[str, Any],
    risk_analysis: Dict[str, Any],
    language: str,
    reason: str,
) -> Dict[str, Any]:
    """Structured local agronomic fallback when Gemini API key is unavailable or unreachable."""
    raw_label = prediction["raw_label"]
    kb = TOMATO_DISEASE_KB.get(raw_label)
    is_mr = language.lower().startswith("mr")
    current = weather.get("current") or {}
    rainfall = weather.get("rainfall") or {}

    if kb:
        name = kb["name_mr"] if is_mr else kb["name_en"]
        symptoms = kb["symptoms_mr"] if is_mr else kb["symptoms_en"]
        causes = kb["causes_mr"] if is_mr else kb["causes_en"]
        prevention = kb["prevention_mr"] if is_mr else kb["prevention_en"]
        treatment = kb["treatment_mr"] if is_mr else kb["treatment_en"]
    else:
        name = prediction["display_name"]
        symptoms = "Refer to local agricultural extension for visual verification."
        causes = "Based strictly on trained image classifier output."
        prevention = "Maintain field sanitation, airflow, and root-zone irrigation."
        treatment = "Consult a qualified local agronomist before applying chemicals."

    env_factors = risk_analysis.get("factors_increasing_risk") or []
    future_items = risk_analysis.get("potential_future_risks") or []
    if is_mr:
        env_summary = (
            f"सध्याचे तापमान {current.get('temperature_c')}°C, आर्द्रता {current.get('relative_humidity_pct')}%, "
            f"मागील 24 तासांत पाऊस {rainfall.get('rainfall_prev_24h_mm')} मिमी आणि अंदाजित मातीची स्थिती: {soil.get('classification_mr')}."
        )
        future_text = (
            ", ".join(f"{f['disease_name_mr']} ({f['environmental_risk_level']})" for f in future_items)
            if future_items
            else "सध्याच्या हवामानात इतर रोगांचा मोठा अतिरिक्त धोका दिसत नाही."
        )
        safety = (
            "कोणतेही बुरशीनाशक किंवा कीटकनाशक वापरण्यापूर्वी बाटलीवरील लेबल वाचा, हातमोजे व मास्क वापरा, "
            "वाऱ्याच्या विरुद्ध दिशेने फवारणी करू नका आणि काढणीपूर्वीचा प्रतीक्षा कालावधी (PHI) पाळा. "
            "योग्य डोससाठी स्थानिक कृषी सहाय्यक किंवा कृषी विज्ञान केंद्राचा (KVK) सल्ला घ्या."
        )
        note = f"Gemini AI अहवाल उपलब्ध नाही ({reason}). हा संरचित अहवाल स्थानिक कृषी मार्गदर्शकावर आधारित आहे."
    else:
        env_summary = (
            f"Current temperature {current.get('temperature_c')}°C, humidity {current.get('relative_humidity_pct')}%, "
            f"past 24h rain {rainfall.get('rainfall_prev_24h_mm')} mm, estimated soil condition: {soil.get('classification')}."
        )
        if env_factors:
            env_summary += " Key drivers: " + " ".join(env_factors[:3])
        future_text = (
            "; ".join(f"{f['disease_name']} ({f['environmental_risk_level']} environmental pressure)" for f in future_items)
            if future_items
            else "No elevated additional disease pressure detected from current weather rules."
        )
        safety = (
            "Always follow the product label rate, wear gloves/mask/eye protection, avoid spraying during strong wind or "
            "just before heavy rain, protect pollinators (spray early morning or late evening when bees are less active), "
            "and respect the pre-harvest interval (PHI). Confirm active ingredients and dosage with a local agricultural officer."
        )
        note = f"Gemini API report unavailable ({reason}). Showing grounded local agronomic guidance instead."

    return {
        "source": "local_knowledge_base_fallback",
        "gemini_used": False,
        "gemini_model": None,
        "language": "mr" if is_mr else "en",
        "notice": note,
        "report": {
            "simple_summary_paragraph": (
                f"{name} ({prediction['confidence_pct']}% ML विश्वास) आढळले आहे. "
                f"{symptoms} हे मुख्यतः {causes} "
                f"सध्याच्या हवामानानुसार तापमान {current.get('temperature_c')}°C, आर्द्रता {current.get('relative_humidity_pct')}% "
                f"आणि अंदाजित मातीची स्थिती {soil.get('classification_mr')} आहे. "
                f"उपाय: {treatment} प्रतिबंधासाठी: {prevention}"
                if is_mr
                else f"The trained model detected {name} ({prediction['confidence_pct']}% ML confidence). "
                f"{symptoms} It is caused because {causes[0].lower() + causes[1:] if causes else causes} "
                f"With current local weather ({current.get('temperature_c')}°C, {current.get('relative_humidity_pct')}% humidity) "
                f"and estimated soil condition '{soil.get('classification')}', the practical solution is: "
                f"{treatment} To prevent further spread: {prevention}"
            ),
            "detected_disease": f"{name} ({prediction['confidence_pct']}% ML confidence)",
            "symptoms": symptoms,
            "possible_causes": causes,
            "environmental_factors": env_summary,
            "potential_future_risks": future_text,
            "preventive_measures": prevention,
            "recommended_treatment": treatment,
            "pesticide_fungicide_guidance_and_safety": safety,
        },
    }


def generate_agricultural_report(
    prediction: Dict[str, Any],
    crop_type: str,
    weather: Dict[str, Any],
    soil: Dict[str, Any],
    risk_analysis: Dict[str, Any],
    language: str = "en",
) -> Dict[str, Any]:
    """Generate a farmer-friendly structured report via the official Google GenAI SDK."""
    api_key = _get_api_key()
    model_name = os.getenv("GEMINI_MODEL", GEMINI_MODEL).strip() or "gemini-2.5-flash"
    is_mr = language.lower().startswith("mr")
    target_lang = "Marathi (मराठी, simple farmer-friendly language)" if is_mr else "English (simple, practical farmer-friendly language)"

    if not api_key:
        return _build_fallback_report(
            prediction=prediction,
            crop_type=crop_type,
            weather=weather,
            soil=soil,
            risk_analysis=risk_analysis,
            language=language,
            reason="GEMINI_API_KEY is not configured in .env",
        )

    context_payload = {
        "plant_type": crop_type,
        "ml_model_primary_prediction": {
            "raw_label": prediction["raw_label"],
            "display_name": prediction["display_name"],
            "is_healthy": prediction["is_healthy"],
            "confidence_pct": prediction["confidence_pct"],
            "alternative_predictions": prediction.get("alternative_predictions", []),
        },
        "weather_current": weather.get("current", {}),
        "location": weather.get("location", {}),
        "rainfall_analysis": {
            k: v
            for k, v in (weather.get("rainfall") or {}).items()
            if k not in {"hourly_forecast_next_24h", "daily_rainfall_summary_past_7d"}
        },
        "estimated_soil_condition": {
            "classification": soil.get("classification"),
            "is_estimate": True,
            "driving_factors": soil.get("driving_factors", []),
            "manual_overrides": soil.get("manual_overrides", {}),
        },
        "rule_based_environmental_risk": {
            "overall_pressure": risk_analysis.get("overall_environmental_pressure"),
            "potential_future_risks": risk_analysis.get("potential_future_risks", []),
            "factors_increasing_risk": risk_analysis.get("factors_increasing_risk", []),
            "factors_decreasing_risk": risk_analysis.get("factors_decreasing_risk", []),
        },
    }

    prompt = f"""
You are RAANVA, an agricultural decision-support assistant helping smallholder farmers.

STRICT GROUNDING RULES:
1. The trained TensorFlow MobileNetV2 ML model is the ONLY authoritative image classifier.
   Its primary prediction is: "{prediction['display_name']}" (raw label: "{prediction['raw_label']}", confidence: {prediction['confidence_pct']}%).
   DO NOT fabricate, guess, or override a different image-based disease diagnosis.
   If the plant is classified as healthy, state clearly that no disease was detected on the leaf image.
2. Clearly distinguish the CONFIRMED image-based detection from POTENTIAL FUTURE environmental risks.
3. Explicitly note that soil condition ("{soil.get('classification')}") is an ESTIMATE from weather/rainfall, not a physical soil sensor reading.
4. DO NOT invent fake disease-risk percentages or unsupported chemical dosages.
5. For viral diseases (e.g., TYLCV, ToMV) or mites, clearly note that fungicides do NOT cure them.
6. Write the ENTIRE response in {target_lang}. Use clear, short, easy-to-understand sentences.

CONTEXT DATA (JSON):
{json.dumps(context_payload, indent=2, ensure_ascii=False)}

Return ONLY valid JSON with these exact 9 string keys:
{{
  "simple_summary_paragraph": "One clear, well-written, farmer-friendly detailed paragraph (5-7 sentences) explaining: (1) what the detected disease/condition is, (2) why it is caused including local weather/rainfall/soil context, and (3) what the practical solutions and preventive actions are.",
  "detected_disease": "...",
  "symptoms": "...",
  "possible_causes": "...",
  "environmental_factors": "...",
  "potential_future_risks": "...",
  "preventive_measures": "...",
  "recommended_treatment": "...",
  "pesticide_fungicide_guidance_and_safety": "..."
}}
""".strip()

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.3,
            ),
        )
        raw_text = (response.text or "").strip()
        parsed = json.loads(raw_text)

        required_keys = [
            "simple_summary_paragraph",
            "detected_disease",
            "symptoms",
            "possible_causes",
            "environmental_factors",
            "potential_future_risks",
            "preventive_measures",
            "recommended_treatment",
            "pesticide_fungicide_guidance_and_safety",
        ]
        cleaned_report = {k: str(parsed.get(k, "")).strip() for k in required_keys}

        return {
            "source": "google_gemini_api",
            "gemini_used": True,
            "gemini_model": model_name,
            "language": "mr" if is_mr else "en",
            "notice": None,
            "report": cleaned_report,
        }
    except Exception as exc:
        return _build_fallback_report(
            prediction=prediction,
            crop_type=crop_type,
            weather=weather,
            soil=soil,
            risk_analysis=risk_analysis,
            language=language,
            reason=f"Gemini API call failed: {type(exc).__name__}",
        )
