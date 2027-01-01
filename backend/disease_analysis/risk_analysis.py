"""Environmental disease risk analysis combining ML prediction, weather & soil.

Clearly separates:
  1. Confirmed image-based detection (from the trained ML model).
  2. Environmental risk factors & potential future risks (rule-based qualitative tiers).

Does NOT invent unvalidated disease-risk percentages.
"""

from __future__ import annotations

from typing import Any, Dict, List

from backend.disease_analysis.knowledge_base import TOMATO_DISEASE_KB


def _check_disease_environment(
    raw_label: str,
    temp_c: float | None,
    humidity_pct: float | None,
    rain_24h_mm: float,
    rain_next_24h_mm: float,
    soil_class: str,
    currently_raining: bool,
) -> Dict[str, Any]:
    kb = TOMATO_DISEASE_KB.get(raw_label)
    if not kb:
        return {"level": "Moderate", "reasons": ["Insufficient rule data for this class."]}

    reasons: List[str] = []
    score = 0

    t_low, t_high = kb["temp_range_c"]
    if temp_c is not None:
        if t_low <= temp_c <= t_high:
            score += 1
            reasons.append(f"Temperature ({temp_c:.1f}°C) falls inside the typical favorable range ({t_low}–{t_high}°C).")
        elif temp_c < t_low - 4 or temp_c > t_high + 4:
            score -= 1
            reasons.append(f"Temperature ({temp_c:.1f}°C) is outside the typical favorable range ({t_low}–{t_high}°C).")

    h_min = kb.get("humidity_min_pct", 0)
    h_max = kb.get("humidity_max_pct", 100)
    if humidity_pct is not None:
        if h_min > 0 and humidity_pct >= h_min:
            score += 1
            reasons.append(f"High humidity ({humidity_pct:.0f}%) strongly supports pathogen activity (≥{h_min}%).")
        elif h_max < 100 and humidity_pct <= h_max:
            score += 1
            reasons.append(f"Dry air ({humidity_pct:.0f}% RH) favors pest/vector buildup (≤{h_max}%).")
        elif h_min > 0 and humidity_pct < h_min - 15:
            score -= 1
            reasons.append(f"Lower humidity ({humidity_pct:.0f}%) helps slow spread.")

    is_wet_soil = soil_class in {"Wet", "Excessively wet"}
    if kb.get("favors_wet"):
        if currently_raining or rain_24h_mm >= 5 or rain_next_24h_mm >= 5 or is_wet_soil:
            score += 1
            parts = []
            if currently_raining:
                parts.append("active rain")
            if rain_24h_mm >= 5:
                parts.append(f"{rain_24h_mm:.1f} mm rain in past 24h")
            if rain_next_24h_mm >= 5:
                parts.append(f"{rain_next_24h_mm:.1f} mm forecast rain")
            if is_wet_soil:
                parts.append(f"estimated soil is '{soil_class}'")
            reasons.append("Wetness promotes splash dispersal and leaf wetness: " + ", ".join(parts) + ".")
        elif rain_24h_mm < 1 and rain_next_24h_mm < 2 and soil_class == "Dry":
            score -= 1
            reasons.append("Dry surface conditions limit spore germination and splash spread.")
    else:
        if raw_label in {
            "Tomato___Spider_mites Two-spotted_spider_mite",
            "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        }:
            if rain_24h_mm >= 10 or currently_raining:
                score -= 1
                reasons.append("Recent/active rainfall helps wash off and temporarily suppress mites/whiteflies.")
            elif rain_24h_mm < 1 and soil_class == "Dry":
                score += 1
                reasons.append("Warm, dry intervals accelerate spider mite and whitefly reproduction.")

    if score >= 2:
        level = "High"
    elif score >= 1:
        level = "Moderate"
    else:
        level = "Low"

    return {"level": level, "score": score, "reasons": reasons}


def analyze_environmental_risk(
    prediction: Dict[str, Any],
    weather: Dict[str, Any],
    soil: Dict[str, Any],
) -> Dict[str, Any]:
    """Produce structured environmental risk analysis distinct from ML detection."""
    primary_label = prediction["raw_label"]
    primary_is_healthy = bool(prediction.get("is_healthy", False))
    confidence = float(prediction.get("confidence", 0.0))

    current = weather.get("current") or {}
    rainfall = weather.get("rainfall") or {}

    temp_c = current.get("temperature_c")
    humidity_pct = current.get("relative_humidity_pct")
    wind_kmh = current.get("wind_speed_kmh")
    rain_24h = float(rainfall.get("rainfall_prev_24h_mm") or 0.0)
    rain_7d = float(rainfall.get("rainfall_prev_7d_mm") or 0.0)
    rain_next_24h = float(rainfall.get("rainfall_next_24h_mm") or 0.0)
    currently_raining = bool(rainfall.get("currently_raining", False))
    soil_class = soil.get("classification", "Moderately moist")

    # Assess environmental pressure for every disease class
    future_risks: List[Dict[str, Any]] = []
    for raw_label, kb in TOMATO_DISEASE_KB.items():
        if raw_label == "Tomato___healthy":
            continue
        env_eval = _check_disease_environment(
            raw_label=raw_label,
            temp_c=temp_c,
            humidity_pct=humidity_pct,
            rain_24h_mm=rain_24h,
            rain_next_24h_mm=rain_next_24h,
            soil_class=soil_class,
            currently_raining=currently_raining,
        )
        if env_eval["level"] in {"High", "Moderate"} and raw_label != primary_label:
            future_risks.append(
                {
                    "raw_label": raw_label,
                    "disease_name": kb["name_en"],
                    "disease_name_mr": kb["name_mr"],
                    "pathogen_type": kb["pathogen_type"],
                    "environmental_risk_level": env_eval["level"],
                    "supporting_reasons": env_eval["reasons"],
                }
            )

    future_risks.sort(key=lambda r: (0 if r["environmental_risk_level"] == "High" else 1, r["disease_name"]))

    # Current conditions that increase vs decrease disease risk overall
    increasing_factors: List[str] = []
    decreasing_factors: List[str] = []

    if humidity_pct is not None:
        if humidity_pct >= 80:
            increasing_factors.append(f"High relative humidity ({humidity_pct:.0f}%) keeps leaves damp and encourages fungal/bacterial pathogens.")
        elif humidity_pct <= 55:
            decreasing_factors.append(f"Moderate/low humidity ({humidity_pct:.0f}%) reduces fungal leaf disease pressure (watch for spider mites/whiteflies if hot).")

    if currently_raining:
        increasing_factors.append("Active rain spreads bacterial and fungal spores via water splash and increases leaf wetness.")
    if rain_24h >= 10:
        increasing_factors.append(f"Heavy rain in the last 24 hours ({rain_24h:.1f} mm) supports splash-borne infections.")
    if rain_7d >= 50:
        increasing_factors.append(f"Wet week overall ({rain_7d:.1f} mm in 7 days) elevates foliar and root-zone disease pressure.")
    if rain_next_24h >= 5:
        increasing_factors.append(f"Upcoming rainfall ({rain_next_24h:.1f} mm forecast in 24h) may wash off sprays and prolong leaf wetness.")
    elif rain_next_24h < 1 and rain_24h < 1:
        decreasing_factors.append("Dry spell (past 24h & next 24h) reduces splash dispersal of fungal/bacterial diseases.")

    if soil_class in {"Wet", "Excessively wet"}:
        increasing_factors.append(f"Estimated soil condition is '{soil_class}', which stresses roots and slows canopy drying.")
    elif soil_class == "Moderately moist":
        decreasing_factors.append("Estimated soil condition is 'Moderately moist', supporting healthy plant vigor.")

    if wind_kmh is not None:
        if 5 <= wind_kmh <= 18:
            decreasing_factors.append(f"Gentle breeze ({wind_kmh:.1f} km/h) helps dry wet foliage.")
        elif wind_kmh < 4:
            increasing_factors.append(f"Calm air ({wind_kmh:.1f} km/h) slows foliage drying inside dense canopies.")
        elif wind_kmh >= 25:
            increasing_factors.append(f"Strong wind ({wind_kmh:.1f} km/h) can spread wind-borne spores and cause leaf abrasion; avoid spraying in high wind.")

    if temp_c is not None:
        if 15 <= temp_c <= 22 and (humidity_pct or 0) >= 80:
            increasing_factors.append(f"Cool, humid air ({temp_c:.1f}°C, {humidity_pct:.0f}% RH) is classic Late Blight weather.")
        elif 24 <= temp_c <= 30 and (humidity_pct or 0) >= 70:
            increasing_factors.append(f"Warm, humid air ({temp_c:.1f}°C, {humidity_pct:.0f}% RH) supports Early Blight, Bacterial Spot, and Target Spot.")
        elif temp_c >= 31 and (humidity_pct or 100) <= 50:
            increasing_factors.append(f"Hot, dry air ({temp_c:.1f}°C, {humidity_pct:.0f}% RH) raises risk of Spider Mites and whitefly-borne virus pressure.")

    # Environmental favorability for the *detected* condition itself
    if primary_is_healthy:
        high_future = any(r["environmental_risk_level"] == "High" for r in future_risks)
        overall_future_level = "High" if high_future else ("Moderate" if future_risks else "Low")
        detected_env_eval = {
            "level": overall_future_level,
            "reasons": [
                "No disease detected on the uploaded leaf image by the ML model.",
                (
                    "However, current weather/soil conditions match high-risk conditions for other tomato diseases listed below."
                    if high_future
                    else "Continue monitoring weather shifts and inspecting lower leaves regularly."
                ),
            ],
        }
    else:
        detected_env_eval = _check_disease_environment(
            raw_label=primary_label,
            temp_c=temp_c,
            humidity_pct=humidity_pct,
            rain_24h_mm=rain_24h,
            rain_next_24h_mm=rain_next_24h,
            soil_class=soil_class,
            currently_raining=currently_raining,
        )

    confidence_note = (
        "High model confidence."
        if confidence >= 0.80
        else (
            "Moderate confidence — consider retaking a clear, well-lit close-up photo of a single affected leaf."
            if confidence >= 0.55
            else "Low confidence — the image may be blurry, poorly lit, or outside the trained tomato leaf classes. Inspect manually or retake the photo."
        )
    )

    return {
        "confirmed_image_detection": {
            "raw_label": primary_label,
            "display_name": prediction["display_name"],
            "is_healthy": primary_is_healthy,
            "confidence": round(confidence, 4),
            "confidence_note": confidence_note,
            "environment_supports_detected_disease": None if primary_is_healthy else detected_env_eval["level"],
            "detected_disease_env_reasons": detected_env_eval["reasons"],
        },
        "potential_future_risks": future_risks[:4],
        "overall_environmental_pressure": (
            "High"
            if any(r["environmental_risk_level"] == "High" for r in future_risks)
            or detected_env_eval["level"] == "High"
            else (
                "Moderate"
                if future_risks or detected_env_eval["level"] == "Moderate"
                else "Low"
            )
        ),
        "factors_increasing_risk": increasing_factors,
        "factors_decreasing_risk": decreasing_factors,
        "methodology_note": (
            "Qualitative risk tiers (Low / Moderate / High) are derived from published tomato disease "
            "temperature, humidity, rainfall, and soil-moisture thresholds. No unvalidated risk percentages are generated."
        ),
    }
