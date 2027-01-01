"""Rule-based soil condition estimator derived from weather and rainfall data.

IMPORTANT: This module produces *estimates*, NOT physical soil sensor readings.
Optional farmer-provided soil observations can be passed to refine the note.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


SOIL_LABELS_MR = {
    "Dry": "कोरडी (Dry)",
    "Moderately moist": "मध्यम ओलसर (Moderately moist)",
    "Wet": "ओली (Wet)",
    "Excessively wet": "अति ओलसर / पाणी साचण्याचा धोका (Excessively wet)",
}


def estimate_soil_condition(
    temperature_c: Optional[float],
    relative_humidity_pct: Optional[float],
    rainfall_prev_24h_mm: Optional[float],
    rainfall_prev_7d_mm: Optional[float],
    rainfall_next_24h_mm: Optional[float],
    hours_since_last_rain: Optional[float],
    et0_prev_24h_mm: Optional[float] = None,
    currently_raining: bool = False,
    manual_soil_type: Optional[str] = None,
    manual_soil_moisture: Optional[str] = None,
    manual_irrigation_notes: Optional[str] = None,
) -> Dict[str, Any]:
    """Classify estimated soil moisture using transparent agronomic rules.

    Categories: Dry | Moderately moist | Wet | Excessively wet.
    Does not emit fabricated soil-moisture sensor percentages.
    """
    r24 = float(rainfall_prev_24h_mm or 0.0)
    r7d = float(rainfall_prev_7d_mm or 0.0)
    rn24 = float(rainfall_next_24h_mm or 0.0)
    temp = float(temperature_c) if temperature_c is not None else 25.0
    rh = float(relative_humidity_pct) if relative_humidity_pct is not None else 60.0
    et0 = float(et0_prev_24h_mm) if et0_prev_24h_mm is not None else None

    # Compute a qualitative water-balance index (internal heuristic, NOT shown as sensor %)
    index = 0.0
    drivers: List[str] = []

    if currently_raining:
        index += 2.0
        drivers.append("Active rainfall is currently adding moisture to the topsoil.")
    if r24 >= 25:
        index += 3.0
        drivers.append(f"Heavy recent rainfall ({r24:.1f} mm in past 24h).")
    elif r24 >= 10:
        index += 2.0
        drivers.append(f"Moderate recent rainfall ({r24:.1f} mm in past 24h).")
    elif r24 >= 2:
        index += 1.0
        drivers.append(f"Light recent rainfall ({r24:.1f} mm in past 24h).")
    else:
        drivers.append(f"Minimal rainfall in past 24h ({r24:.1f} mm).")

    if r7d >= 80:
        index += 2.5
        drivers.append(f"Very high 7-day cumulative rainfall ({r7d:.1f} mm).")
    elif r7d >= 40:
        index += 1.5
        drivers.append(f"Substantial 7-day cumulative rainfall ({r7d:.1f} mm).")
    elif r7d >= 15:
        index += 0.8
        drivers.append(f"Moderate 7-day rainfall ({r7d:.1f} mm).")

    if hours_since_last_rain is not None:
        if hours_since_last_rain <= 6:
            index += 1.0
            drivers.append(f"Very recent rain ({hours_since_last_rain:.1f}h ago) limits topsoil drying.")
        elif hours_since_last_rain >= 96:
            index -= 1.2
            drivers.append(f"Long dry interval ({hours_since_last_rain / 24:.1f} days since last recorded rain).")
        elif hours_since_last_rain >= 48:
            index -= 0.6
            drivers.append(f"No rain for {hours_since_last_rain:.0f}h allows surface drying.")
    elif r7d < 0.5:
        index -= 1.2
        drivers.append("No measurable rainfall recorded during the past 7 days.")

    if et0 is not None:
        if et0 >= 5.0:
            index -= 1.0
            drivers.append(f"High evapotranspiration (ET₀ {et0:.1f} mm/day) accelerates soil drying.")
        elif et0 <= 2.0:
            index += 0.5
            drivers.append(f"Low evapotranspiration (ET₀ {et0:.1f} mm/day) slows moisture loss.")
    else:
        # Approximate evaporative demand using temperature & humidity when ET0 unavailable
        if temp >= 32 and rh <= 45:
            index -= 1.0
            drivers.append(f"Hot, dry air ({temp:.1f}°C, {rh:.0f}% RH) accelerates evaporation.")
        elif temp <= 22 and rh >= 80:
            index += 0.7
            drivers.append(f"Cool, humid air ({temp:.1f}°C, {rh:.0f}% RH) slows evaporation.")

    # Upcoming rain affects near-term moisture outlook
    upcoming_note: Optional[str] = None
    if rn24 >= 20:
        index += 0.6
        upcoming_note = f"Significant rain forecast in next 24h ({rn24:.1f} mm) — soil is likely to become wetter."
        drivers.append(upcoming_note)
    elif rn24 >= 5:
        index += 0.3
        upcoming_note = f"Light-to-moderate rain forecast in next 24h ({rn24:.1f} mm) may increase surface wetness."
        drivers.append(upcoming_note)
    else:
        upcoming_note = "Little or no rain expected in the next 24h."

    # Soil drainage adjustment from optional farmer-provided soil type
    if manual_soil_type:
        st_lower = manual_soil_type.strip().lower()
        if any(k in st_lower for k in ["clay", "black", "काळी", "चिकण"]):
            index += 0.6
            drivers.append(f"Manual soil type ({manual_soil_type}) retains moisture longer and drains more slowly.")
        elif any(k in st_lower for k in ["sandy", "वालुकामय", "रेताड"]):
            index -= 0.7
            drivers.append(f"Manual soil type ({manual_soil_type}) drains faster and dries sooner.")
        else:
            drivers.append(f"Manual soil type noted: {manual_soil_type}.")

    # Classify into the 4 required categories
    if index >= 4.5:
        classification = "Excessively wet"
        drainage_warning = "High risk of waterlogging, root hypoxia, and splash-dispersed pathogens. Avoid irrigation and clear field drainage."
    elif index >= 2.2:
        classification = "Wet"
        drainage_warning = "Topsoil is likely wet. Hold off on irrigation and check leaf wetness and lower-canopy airflow."
    elif index >= 0.4:
        classification = "Moderately moist"
        drainage_warning = "Balanced moisture range for tomato growth. Monitor topsoil before next irrigation."
    else:
        classification = "Dry"
        drainage_warning = "Topsoil may be dry. Check soil at root zone depth (5–10 cm) before irrigating; avoid wetting foliage."

    manual_inputs_provided = any([
        manual_soil_type and manual_soil_type.strip(),
        manual_soil_moisture and manual_soil_moisture.strip(),
        manual_irrigation_notes and manual_irrigation_notes.strip(),
    ])

    return {
        "classification": classification,
        "classification_mr": SOIL_LABELS_MR.get(classification, classification),
        "is_estimate": True,
        "disclaimer": (
            "Estimated from recent rainfall, forecast rain, temperature, humidity, and evapotranspiration (ET₀). "
            "This is NOT a direct soil moisture sensor measurement."
        ),
        "disclaimer_mr": (
            "हा अंदाज अलीकडील पाऊस, पुढील अंदाज, तापमान, आर्द्रता आणि बाष्पीभवनावर (ET₀) आधारित आहे. "
            "हे प्रत्यक्ष माती सेन्सरचे मोजमाप नाही."
        ),
        "driving_factors": drivers,
        "upcoming_rainfall_impact": upcoming_note,
        "practical_guidance": drainage_warning,
        "water_balance_inputs": {
            "rainfall_prev_24h_mm": rainfall_prev_24h_mm,
            "rainfall_prev_7d_mm": rainfall_prev_7d_mm,
            "rainfall_next_24h_mm": rainfall_next_24h_mm,
            "et0_prev_24h_mm": et0_prev_24h_mm,
            "hours_since_last_rain": hours_since_last_rain,
            "temperature_c": temperature_c,
            "relative_humidity_pct": relative_humidity_pct,
        },
        "manual_overrides": {
            "provided": bool(manual_inputs_provided),
            "soil_type": manual_soil_type.strip() if manual_soil_type and manual_soil_type.strip() else None,
            "observed_moisture": manual_soil_moisture.strip() if manual_soil_moisture and manual_soil_moisture.strip() else None,
            "irrigation_notes": manual_irrigation_notes.strip() if manual_irrigation_notes and manual_irrigation_notes.strip() else None,
        },
    }
