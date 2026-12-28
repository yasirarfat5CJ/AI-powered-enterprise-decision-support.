import json
from pathlib import Path

import pandas as pd

from src.historical_weather import WEATHER_SOURCE, add_historical_weather


DEMO_TELEMETRY = Path(__file__).resolve().parents[1] / "data" / "demo" / "shipment_telemetry.csv"
SOP_NAME = "Cold-Chain & Transit Anomalies SOP v2.4"
CRITICAL_TEMP_C = 4.0
ELEVATED_DELAY_PROBABILITY = 0.65


def classify_shipment_risk(shipment: pd.Series) -> tuple[str, str]:
    if shipment.temperature_c > CRITICAL_TEMP_C:
        return "High Risk", f"{shipment.temperature_c:g} °C exceeds the SOP breach threshold of {CRITICAL_TEMP_C:g} °C."
    if not shipment.min_c <= shipment.temperature_c <= shipment.max_c:
        return "Moderate Risk", f"{shipment.temperature_c:g} °C is outside the product range of {shipment.min_c:g}–{shipment.max_c:g} °C."
    if shipment.delay_probability > ELEVATED_DELAY_PROBABILITY:
        return "Moderate Risk", f"Delay probability is {shipment.delay_probability:.0%}, above the demo watch threshold of {ELEVATED_DELAY_PROBABILITY:.0%}."
    return "Low Risk", "Temperature is within the product range and delay probability is within the demo watch threshold."


def load_demo_telemetry() -> pd.DataFrame:
    telemetry = pd.read_csv(DEMO_TELEMETRY)
    telemetry["observed_at"] = pd.to_datetime(telemetry["observed_at"], utc=True)
    telemetry["reported_at"] = telemetry["observed_at"].dt.strftime("%d %b %Y, %H:%M UTC")
    telemetry[["risk", "risk_reason"]] = telemetry.apply(classify_shipment_risk, axis=1, result_type="expand")
    return telemetry.sort_values("observed_at")


def high_risk_products(replay_at: pd.Timestamp | None = None) -> str:
    telemetry = load_demo_telemetry()
    if replay_at is None:
        replay_at = telemetry["observed_at"].max()
    readings = telemetry[telemetry["observed_at"].le(replay_at)]
    latest = readings.drop_duplicates("shipment_id", keep="last")
    high = latest[latest["risk"].eq("High Risk")]
    heading = f"**Demo cargo risk · {replay_at:%d %b %Y, %H:%M UTC}**"
    if high.empty:
        return f"{heading}\n\nNo shipments have high cargo risk at this replay time."
    products = [
        f"- **{row.product}** · {row.shipment_id} on {row.vehicle_id} in {row.location}. {row.risk_reason}"
        for row in high.itertuples()
    ]
    return heading + "\n\n" + "\n".join(products)


def recommended_actions(shipment: pd.Series) -> list[dict[str, str]]:
    actions = []
    if shipment.temperature_c > CRITICAL_TEMP_C:
        actions.append({
            "action": "Contact the driver to restart the auxiliary cooling unit.",
            "reference": f"{SOP_NAME}, §1 (temperature above 4 °C)",
        })
    elif not shipment.min_c <= shipment.temperature_c <= shipment.max_c:
        actions.append({"action": "Ask the driver to verify the sensor and refrigeration setpoint."})
    if shipment.risk == "High Risk" and shipment.delay_probability > ELEVATED_DELAY_PROBABILITY:
        actions.append({
            "action": "Escalate to the Tier 2 Logistics Manager.",
            "reference": f"{SOP_NAME}, §3 (High Risk with delay probability above 65%)",
        })
    return actions or [{"action": "Confirm the ETA with dispatch and monitor the next reading."}]


def demo_shipment_context(shipment_id: str, replay_at: str | None = None) -> str | None:
    telemetry = load_demo_telemetry()
    if not telemetry["shipment_id"].eq(shipment_id).any():
        return None

    # Use the same batch as the monitor so both views share cached weather lookups.
    telemetry = add_historical_weather(telemetry)
    if replay_at:
        telemetry = telemetry[telemetry["observed_at"].le(pd.Timestamp(replay_at))]
    history = telemetry[telemetry["shipment_id"].eq(shipment_id)]
    if history.empty:
        return None

    latest = history.iloc[-1]
    readings = history.drop(columns="reported_at").to_json(orient="records", date_format="iso")
    return json.dumps(
        {
            "shipment_id": shipment_id,
            "product_name": latest["product"],
            "vehicle_id": latest.vehicle_id,
            "replay_as_of_utc": replay_at,
            "weather_source": WEATHER_SOURCE,
            "readings_oldest_first": json.loads(readings),
            "recommended_actions_for_latest_reading": recommended_actions(latest),
        },
        ensure_ascii=False,
    )
