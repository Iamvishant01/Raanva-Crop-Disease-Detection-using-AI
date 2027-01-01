"""Rainfall history and upcoming forecast analysis from Open-Meteo hourly data."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def _parse_iso_to_utc(ts: str, tz_offset_seconds: int = 0) -> datetime:
    """Parse Open-Meteo timestamp (local or ISO) into a UTC-aware datetime."""
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        from datetime import timedelta
        dt = dt.replace(tzinfo=timezone(timedelta(seconds=tz_offset_seconds)))
    return dt.astimezone(timezone.utc)


def _format_duration_hours(hours: Optional[float]) -> Optional[str]:
    if hours is None:
        return None
    if hours < 1.0:
        mins = max(1, int(round(hours * 60)))
        return f"{mins} min"
    whole_h = int(hours)
    mins = int(round((hours - whole_h) * 60))
    if mins == 60:
        whole_h += 1
        mins = 0
    if whole_h >= 48:
        days = whole_h // 24
        rem_h = whole_h % 24
        return f"{days}d {rem_h}h" if rem_h else f"{days}d"
    return f"{whole_h}h {mins}m" if mins else f"{whole_h}h"


def analyze_rainfall(
    hourly_times: List[str],
    hourly_precip_mm: List[Optional[float]],
    hourly_precip_prob: List[Optional[float]],
    hourly_et0_mm: Optional[List[Optional[float]]] = None,
    reference_time_iso: Optional[str] = None,
    utc_offset_seconds: int = 0,
    rain_threshold_mm: float = 0.1,
    prob_threshold_pct: float = 40.0,
) -> Dict[str, Any]:
    """Compute rainfall totals, elapsed time since last rain, and ETA to next rain.

    All outputs are strictly derived from the provided Open-Meteo hourly series.
    Returns explicit null/None values when the data window does not contain a rain event.
    """
    if not hourly_times or not hourly_precip_mm:
        return {
            "rainfall_prev_24h_mm": None,
            "rainfall_prev_7d_mm": None,
            "rainfall_next_24h_mm": None,
            "rainfall_next_48h_mm": None,
            "rainfall_next_72h_mm": None,
            "max_precip_prob_next_24h_pct": None,
            "max_precip_prob_next_72h_pct": None,
            "et0_prev_24h_mm": None,
            "et0_next_24h_mm": None,
            "currently_raining": False,
            "hours_since_last_rain": None,
            "time_since_last_rain_display": None,
            "last_rain_time": None,
            "last_rain_amount_mm": None,
            "hours_until_next_rain": None,
            "time_until_next_rain_display": None,
            "next_rain_time": None,
            "next_rain_amount_mm": None,
            "next_rain_probability_pct": None,
            "next_rain_basis": None,
            "hourly_forecast_next_24h": [],
            "daily_rainfall_summary_past_7d": [],
            "data_window_hours": 0,
        }

    parsed_times = [_parse_iso_to_utc(t, utc_offset_seconds) for t in hourly_times]
    if reference_time_iso:
        now_dt = _parse_iso_to_utc(reference_time_iso, utc_offset_seconds)
    else:
        now_dt = datetime.now(timezone.utc)

    # Locate the hourly slot closest to (and <=) now
    now_idx = 0
    for i, dt in enumerate(parsed_times):
        if dt <= now_dt:
            now_idx = i
        else:
            break

    def safe_num(arr: Optional[List[Optional[float]]], idx: int) -> float:
        if arr is None or idx < 0 or idx >= len(arr) or arr[idx] is None:
            return 0.0
        return float(arr[idx])

    def safe_opt(arr: Optional[List[Optional[float]]], idx: int) -> Optional[float]:
        if arr is None or idx < 0 or idx >= len(arr) or arr[idx] is None:
            return None
        return float(arr[idx])

    def window_sum(arr: Optional[List[Optional[float]]], start: int, end: int) -> Optional[float]:
        if arr is None:
            return None
        s = max(0, start)
        e = min(len(arr), end)
        if e <= s:
            return None
        vals = [float(v) for v in arr[s:e] if v is not None]
        return round(sum(vals), 2) if vals else 0.0

    def window_max(arr: Optional[List[Optional[float]]], start: int, end: int) -> Optional[float]:
        if arr is None:
            return None
        s = max(0, start)
        e = min(len(arr), end)
        vals = [float(v) for v in arr[s:e] if v is not None]
        return round(max(vals), 1) if vals else None

    rain_prev_24h = window_sum(hourly_precip_mm, now_idx - 24, now_idx + 1)
    rain_prev_7d = window_sum(hourly_precip_mm, now_idx - 168, now_idx + 1)
    rain_next_24h = window_sum(hourly_precip_mm, now_idx + 1, now_idx + 25)
    rain_next_48h = window_sum(hourly_precip_mm, now_idx + 1, now_idx + 49)
    rain_next_72h = window_sum(hourly_precip_mm, now_idx + 1, now_idx + 73)

    max_prob_24h = window_max(hourly_precip_prob, now_idx + 1, now_idx + 25)
    max_prob_72h = window_max(hourly_precip_prob, now_idx + 1, now_idx + 73)

    et0_prev_24h = window_sum(hourly_et0_mm, now_idx - 24, now_idx + 1)
    et0_next_24h = window_sum(hourly_et0_mm, now_idx + 1, now_idx + 25)

    current_precip = safe_num(hourly_precip_mm, now_idx)
    currently_raining = current_precip >= rain_threshold_mm

    # Last recorded rainfall (walking backward from now_idx)
    hours_since_last_rain: Optional[float] = None
    last_rain_time: Optional[str] = None
    last_rain_amount_mm: Optional[float] = None
    if currently_raining:
        hours_since_last_rain = 0.0
        last_rain_time = hourly_times[now_idx]
        last_rain_amount_mm = round(current_precip, 2)
    else:
        for i in range(now_idx - 1, -1, -1):
            p = safe_num(hourly_precip_mm, i)
            if p >= rain_threshold_mm:
                delta_h = max(0.0, (now_dt - parsed_times[i]).total_seconds() / 3600.0)
                hours_since_last_rain = round(delta_h, 1)
                last_rain_time = hourly_times[i]
                last_rain_amount_mm = round(p, 2)
                break

    # Next forecast rainfall (prefer measurable precipitation >= threshold, else high probability)
    hours_until_next_rain: Optional[float] = None
    next_rain_time: Optional[str] = None
    next_rain_amount_mm: Optional[float] = None
    next_rain_prob_pct: Optional[float] = None
    next_rain_basis: Optional[str] = None

    for i in range(now_idx + 1, len(hourly_times)):
        p = safe_num(hourly_precip_mm, i)
        prob = safe_opt(hourly_precip_prob, i)
        if p >= rain_threshold_mm:
            delta_h = max(0.0, (parsed_times[i] - now_dt).total_seconds() / 3600.0)
            hours_until_next_rain = round(delta_h, 1)
            next_rain_time = hourly_times[i]
            next_rain_amount_mm = round(p, 2)
            next_rain_prob_pct = round(prob, 1) if prob is not None else None
            next_rain_basis = "forecast_precipitation"
            break

    if hours_until_next_rain is None:
        for i in range(now_idx + 1, len(hourly_times)):
            prob = safe_opt(hourly_precip_prob, i)
            if prob is not None and prob >= prob_threshold_pct:
                delta_h = max(0.0, (parsed_times[i] - now_dt).total_seconds() / 3600.0)
                hours_until_next_rain = round(delta_h, 1)
                next_rain_time = hourly_times[i]
                next_rain_amount_mm = round(safe_num(hourly_precip_mm, i), 2)
                next_rain_prob_pct = round(prob, 1)
                next_rain_basis = "precipitation_probability"
                break

    # Hourly forecast slice (next 24h) for UI chart/table
    hourly_next_24h = []
    for i in range(now_idx + 1, min(len(hourly_times), now_idx + 25)):
        hourly_next_24h.append(
            {
                "time": hourly_times[i],
                "precipitation_mm": round(safe_num(hourly_precip_mm, i), 2),
                "probability_pct": safe_opt(hourly_precip_prob, i),
            }
        )

    # Past 7 days grouped by date
    daily_map: Dict[str, float] = {}
    start_7d = max(0, now_idx - 168)
    for i in range(start_7d, now_idx + 1):
        day = hourly_times[i][:10]
        daily_map[day] = round(daily_map.get(day, 0.0) + safe_num(hourly_precip_mm, i), 2)
    daily_past_7d = [{"date": d, "rainfall_mm": v} for d, v in sorted(daily_map.items())[-7:]]

    return {
        "rainfall_prev_24h_mm": rain_prev_24h,
        "rainfall_prev_7d_mm": rain_prev_7d,
        "rainfall_next_24h_mm": rain_next_24h,
        "rainfall_next_48h_mm": rain_next_48h,
        "rainfall_next_72h_mm": rain_next_72h,
        "max_precip_prob_next_24h_pct": max_prob_24h,
        "max_precip_prob_next_72h_pct": max_prob_72h,
        "et0_prev_24h_mm": et0_prev_24h,
        "et0_next_24h_mm": et0_next_24h,
        "currently_raining": currently_raining,
        "hours_since_last_rain": hours_since_last_rain,
        "time_since_last_rain_display": (
            "Currently raining" if currently_raining else _format_duration_hours(hours_since_last_rain)
        ),
        "last_rain_time": last_rain_time,
        "last_rain_amount_mm": last_rain_amount_mm,
        "hours_until_next_rain": hours_until_next_rain,
        "time_until_next_rain_display": _format_duration_hours(hours_until_next_rain),
        "next_rain_time": next_rain_time,
        "next_rain_amount_mm": next_rain_amount_mm,
        "next_rain_probability_pct": next_rain_prob_pct,
        "next_rain_basis": next_rain_basis,
        "hourly_forecast_next_24h": hourly_next_24h,
        "daily_rainfall_summary_past_7d": daily_past_7d,
        "data_window_hours": len(hourly_times),
        "rain_detection_threshold_mm": rain_threshold_mm,
    }
