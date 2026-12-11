from functools import lru_cache
from time import monotonic

import pandas as pd
import requests


ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_SOURCE = "Open-Meteo Historical Weather (hourly reanalysis)"
CONDITIONS = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Rime fog", 51: "Light drizzle", 53: "Moderate drizzle", 55: "Heavy drizzle",
    56: "Light freezing drizzle", 57: "Heavy freezing drizzle", 61: "Light rain", 63: "Moderate rain",
    65: "Heavy rain", 66: "Light freezing rain", 67: "Heavy freezing rain", 71: "Light snow",
    73: "Moderate snow", 75: "Heavy snow", 77: "Snow grains", 80: "Light rain showers",
    81: "Moderate rain showers", 82: "Violent rain showers", 85: "Light snow showers",
    86: "Heavy snow showers", 95: "Thunderstorm", 96: "Thunderstorm with light hail",
    99: "Thunderstorm with heavy hail",
}
HIGH_HAZARDS = {56, 57, 66, 67, 95, 96, 99}
MODERATE_HAZARDS = {45, 48, 63, 65, 71, 73, 75, 77, 81, 82, 85, 86}
UNKNOWN_WEATHER = {
    "weather_risk": "Unknown",
    "weather_condition": None,
    "weather_reason": "No archived weather data is available for this location and hour.",
    "weather_at": None,
    "outdoor_temperature_c": None,
    "wind_gust_kmh": None,
}


def weather_risk(code: int) -> tuple[str, str]:
    condition = CONDITIONS[code]
    if code in HIGH_HAZARDS:
        return "High Risk", f"{condition} meets the demo’s high weather-risk rule. Review route conditions with dispatch."
    if code in MODERATE_HAZARDS:
        return "Moderate Risk", f"{condition} meets the demo’s moderate weather-risk rule. Check for delays and monitor conditions."
    return "Low Risk", f"{condition} does not meet the demo’s elevated weather-risk rules."


@lru_cache(maxsize=32)
def _load_weather_day(
    day: str, coordinates: tuple[tuple[float, float], ...], _cache_window: int
) -> dict[tuple[float, float, str], dict]:
    try:
        response = requests.get(
            ARCHIVE_URL,
            params={
                "latitude": ",".join(str(latitude) for latitude, _ in coordinates),
                "longitude": ",".join(str(longitude) for _, longitude in coordinates),
                "start_date": day,
                "end_date": day,
                "hourly": "weather_code,temperature_2m,wind_gusts_10m",
                "timezone": "UTC",
                "wind_speed_unit": "kmh",
            },
            timeout=5,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        return {}

    locations = payload if isinstance(payload, list) else [payload]
    if len(locations) != len(coordinates):
        return {}

    weather = {}
    for (latitude, longitude), location in zip(coordinates, locations):
        if not isinstance(location, dict) or location.get("utc_offset_seconds") != 0:
            continue
        hourly = location.get("hourly")
        if not isinstance(hourly, dict):
            continue
        hours, codes, temperatures, gusts = (hourly.get(field) for field in (
            "time", "weather_code", "temperature_2m", "wind_gusts_10m",
        ))
        if not all(isinstance(values, list) for values in (hours, codes, temperatures, gusts)):
            continue

        for hour, code, temperature, gust in zip(hours, codes, temperatures, gusts):
            if not isinstance(hour, str) or not isinstance(code, int) or code not in CONDITIONS:
                continue
            risk, reason = weather_risk(code)
            weather[latitude, longitude, hour] = {
                "weather_risk": risk,
                "weather_condition": CONDITIONS[code],
                "weather_reason": reason,
                "weather_at": f"{hour}:00Z",
                "outdoor_temperature_c": temperature,
                "wind_gust_kmh": gust,
            }
    return weather


def add_historical_weather(telemetry: pd.DataFrame) -> pd.DataFrame:
    # Fetch each day's locations together. Expire results periodically so failed requests can recover.
    cache_window = int(monotonic() // 900)
    timestamps = telemetry["observed_at"].dt.strftime("%Y-%m-%d")
    weather = {}
    for day, readings in telemetry.groupby(timestamps, sort=False):
        positions = readings[["latitude", "longitude"]].dropna().drop_duplicates()
        coordinates = tuple(sorted(positions.itertuples(index=False, name=None)))
        if coordinates:
            weather.update(_load_weather_day(day, coordinates, cache_window))

    hours = telemetry["observed_at"].dt.floor("h").dt.strftime("%Y-%m-%dT%H:%M")
    snapshots = [
        weather.get((latitude, longitude, hour), UNKNOWN_WEATHER)
        for latitude, longitude, hour in zip(telemetry["latitude"], telemetry["longitude"], hours)
    ]
    return telemetry.join(pd.DataFrame(snapshots, index=telemetry.index, columns=list(UNKNOWN_WEATHER)))
