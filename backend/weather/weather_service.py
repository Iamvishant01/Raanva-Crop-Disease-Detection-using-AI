"""Open-Meteo weather, forecast, and geocoding service for RAANVA."""

from __future__ import annotations

from typing import Any, Dict, Optional

import httpx

from backend.config import (
    OPEN_METEO_FORECAST_URL,
    OPEN_METEO_GEOCODING_URL,
    OPEN_METEO_REVERSE_GEOCODING_URL,
)
from backend.weather.rainfall_analysis import analyze_rainfall


class WeatherServiceError(RuntimeError):
    """Raised when weather or geocoding retrieval fails cleanly."""


async def geocode_place(query: str) -> Dict[str, Any]:
    """Resolve a manual location string (village/city/district) to lat/lon."""
    cleaned = query.strip()
    if not cleaned:
        raise WeatherServiceError("Please enter a valid location name.")

    params = {
        "name": cleaned,
        "count": 5,
        "language": "en",
        "format": "json",
    }
    try:
        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.get(OPEN_METEO_GEOCODING_URL, params=params)
            resp.raise_for_status()
            data = resp.json()
    except httpx.RequestError as exc:
        raise WeatherServiceError(
            "Unable to reach geocoding service. Check your internet connection or enter latitude/longitude directly."
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise WeatherServiceError(f"Geocoding service returned HTTP {exc.response.status_code}.") from exc

    results = data.get("results") or []
    if not results:
        raise WeatherServiceError(
            f"Location '{cleaned}' was not found. Try a nearby city/district name or enter coordinates."
        )

    top = results[0]
    parts = [p for p in [top.get("name"), top.get("admin1"), top.get("country")] if p]
    return {
        "latitude": float(top["latitude"]),
        "longitude": float(top["longitude"]),
        "display_name": ", ".join(parts),
        "country": top.get("country"),
        "region": top.get("admin1"),
        "timezone": top.get("timezone"),
    }


async def reverse_geocode(latitude: float, longitude: float) -> Optional[str]:
    """Best-effort human-readable place name for GPS coordinates."""
    params = {
        "lat": latitude,
        "lon": longitude,
        "format": "json",
        "zoom": 10,
    }
    headers = {"User-Agent": "RAANVA-Crop-Disease-Advisor/1.0"}
    try:
        async with httpx.AsyncClient(timeout=6.0, headers=headers) as client:
            resp = await client.get(OPEN_METEO_REVERSE_GEOCODING_URL, params=params)
            resp.raise_for_status()
            data = resp.json()
        addr = data.get("address") or {}
        parts = [
            addr.get("village") or addr.get("town") or addr.get("city") or addr.get("county"),
            addr.get("state_district") or addr.get("state"),
            addr.get("country"),
        ]
        label = ", ".join(p for p in parts if p)
        return label or data.get("display_name")
    except Exception:
        return None


async def fetch_weather(
    latitude: float,
    longitude: float,
    location_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Retrieve current weather, 7-day past rainfall, forecast & ET0 from Open-Meteo."""
    if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
        raise WeatherServiceError("Latitude must be in [-90, 90] and longitude in [-180, 180].")

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": (
            "temperature_2m,relative_humidity_2m,precipitation,rain,"
            "wind_speed_10m,weather_code,cloud_cover"
        ),
        "hourly": "precipitation,precipitation_probability,temperature_2m,relative_humidity_2m,et0_fao_evapotranspiration",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,et0_fao_evapotranspiration",
        "past_days": 7,
        "forecast_days": 5,
        "timezone": "auto",
    }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(OPEN_METEO_FORECAST_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()
    except httpx.RequestError as exc:
        raise WeatherServiceError(
            "Could not connect to Open-Meteo weather API. Please check your internet connection."
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise WeatherServiceError(f"Open-Meteo API returned HTTP {exc.response.status_code}.") from exc

    current = payload.get("current") or {}
    hourly = payload.get("hourly") or {}
    daily = payload.get("daily") or {}
    utc_offset_s = int(payload.get("utc_offset_seconds", 0))

    rainfall = analyze_rainfall(
        hourly_times=hourly.get("time") or [],
        hourly_precip_mm=hourly.get("precipitation") or [],
        hourly_precip_prob=hourly.get("precipitation_probability") or [],
        hourly_et0_mm=hourly.get("et0_fao_evapotranspiration"),
        reference_time_iso=current.get("time"),
        utc_offset_seconds=utc_offset_s,
    )

    resolved_name = location_name
    if not resolved_name:
        resolved_name = await reverse_geocode(latitude, longitude)
    if not resolved_name:
        resolved_name = f"{latitude:.4f}, {longitude:.4f}"

    # Upcoming 5-day compact daily forecast (from today onward)
    daily_times = daily.get("time") or []
    daily_tmax = daily.get("temperature_2m_max") or []
    daily_tmin = daily.get("temperature_2m_min") or []
    daily_rain = daily.get("precipitation_sum") or []
    daily_prob = daily.get("precipitation_probability_max") or []
    daily_et0 = daily.get("et0_fao_evapotranspiration") or []

    today_str = (current.get("time") or "")[:10]
    upcoming_daily = []
    for i, day in enumerate(daily_times):
        if today_str and day < today_str:
            continue
        upcoming_daily.append(
            {
                "date": day,
                "temp_max_c": daily_tmax[i] if i < len(daily_tmax) else None,
                "temp_min_c": daily_tmin[i] if i < len(daily_tmin) else None,
                "precipitation_sum_mm": daily_rain[i] if i < len(daily_rain) else None,
                "precipitation_prob_max_pct": daily_prob[i] if i < len(daily_prob) else None,
                "et0_mm": daily_et0[i] if i < len(daily_et0) else None,
            }
        )

    return {
        "source": "Open-Meteo",
        "location": {
            "name": resolved_name,
            "latitude": round(latitude, 5),
            "longitude": round(longitude, 5),
            "timezone": payload.get("timezone"),
            "elevation_m": payload.get("elevation"),
        },
        "current": {
            "observed_at": current.get("time"),
            "temperature_c": current.get("temperature_2m"),
            "relative_humidity_pct": current.get("relative_humidity_2m"),
            "precipitation_mm": current.get("precipitation"),
            "rain_mm": current.get("rain"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
            "cloud_cover_pct": current.get("cloud_cover"),
            "weather_code": current.get("weather_code"),
        },
        "rainfall": rainfall,
        "daily_forecast": upcoming_daily[:5],
    }
