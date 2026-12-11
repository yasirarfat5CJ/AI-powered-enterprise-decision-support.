from collections.abc import Callable

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from src.demo_shipments import load_demo_telemetry, recommended_actions
from src.historical_weather import WEATHER_SOURCE, add_historical_weather

RISK_COLORS = {
    "High Risk": [248, 113, 113],
    "Moderate Risk": [251, 191, 36],
    "Low Risk": [52, 211, 153],
}
MAP_LAYER_ID = "shipment-locations"
SELECTED_SHIPMENT = "monitor_selected_shipment"


def temperature_chart(history: pd.DataFrame) -> alt.LayerChart:
    base = alt.Chart(history).encode(
        x=alt.X("observed_at:T", title="Reading time (UTC)", scale=alt.Scale(type="utc")),
    )
    y = alt.Y("min_c:Q", title="Temperature (°C)", scale=alt.Scale(zero=False))
    allowed_range = alt.Chart(history.tail(1)).mark_rect(color="#2dd4bf", opacity=0.2).encode(y=y, y2="max_c:Q")
    readings = base.mark_line(color="#60a5fa", point=True, strokeWidth=2).encode(
        y=alt.Y("temperature_c:Q", title="Temperature (°C)", scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip("reported_at:N", title="Reported"),
            alt.Tooltip("temperature_c:Q", title="Temperature (°C)", format=".1f"),
        ],
    )
    return (allowed_range + readings).properties(height=215).configure_axis(
        labelColor="#cbd5e1", titleColor="#e2e8f0", gridColor="#334155", domainColor="#64748b"
    )


def render_shipment_monitor(on_ask: Callable[[str, str], None]) -> None:
    telemetry = add_historical_weather(load_demo_telemetry())

    st.title("Shipment Monitor")
    st.caption("Synthetic telemetry replay with historical weather at the reported GPS locations.")
    reading_times = telemetry["observed_at"].drop_duplicates().tolist()
    replay_at = st.select_slider(
        "Replay as of (UTC)", options=reading_times,
        value=st.session_state.get("last_shipment_replay", reading_times[-1]),
        format_func=lambda timestamp: timestamp.strftime("%d %b, %H:%M"),
        key="shipment_replay_time",
    )
    st.session_state.last_shipment_replay = replay_at
    replay = telemetry[telemetry["observed_at"].le(replay_at)]
    latest = replay.drop_duplicates("shipment_id", keep="last").set_index("shipment_id", drop=False)

    risk_filters = {
        "High risk (cargo or weather)": latest["risk"].eq("High Risk") | latest["weather_risk"].eq("High Risk"),
        "All risks": pd.Series(True, index=latest.index),
        "High cargo risk": latest["risk"].eq("High Risk"),
        "Moderate cargo risk": latest["risk"].eq("Moderate Risk"),
        "Low cargo risk": latest["risk"].eq("Low Risk"),
        "Elevated weather risk": latest["weather_risk"].isin(["Moderate Risk", "High Risk"]),
        "Unknown weather risk": latest["weather_risk"].eq("Unknown"),
    }
    risk_col, product_col, vehicle_col = st.columns(3)
    risk = risk_col.selectbox("Risk", list(risk_filters))
    product = product_col.selectbox("Product", ["All products", *sorted(telemetry["product"].unique())])
    vehicle = vehicle_col.selectbox("Vehicle", ["All vehicles", *sorted(telemetry["vehicle_id"].unique())])

    visible = latest[
        risk_filters[risk]
        & ((product == "All products") | latest["product"].eq(product))
        & ((vehicle == "All vehicles") | latest["vehicle_id"].eq(vehicle))
    ].sort_values(["delay_probability", "observed_at"], ascending=False)

    st.subheader("Shipment queue")
    if visible.empty:
        st.info("No shipments match these filters.")
        return

    if st.session_state.get(SELECTED_SHIPMENT) not in visible.index:
        st.session_state[SELECTED_SHIPMENT] = visible.index[0]

    queue_key = f"shipment_queue:{replay_at.value}:{risk}:{product}:{vehicle}"
    map_key = f"shipment_map:{replay_at.value}:{risk}:{product}:{vehicle}"

    def select_row() -> None:
        rows = st.session_state[queue_key]["selection"]["rows"]
        if rows:
            st.session_state[SELECTED_SHIPMENT] = visible.index[rows[0]]

    def select_pin() -> None:
        objects = st.session_state[map_key]["selection"]["objects"].get(MAP_LAYER_ID, [])
        if objects:
            shipment_id = objects[0]["shipment_id"]
            st.session_state[SELECTED_SHIPMENT] = shipment_id
            st.session_state[queue_key] = {"selection": {"rows": [visible.index.get_loc(shipment_id)]}}

    st.caption(f"Showing {len(visible)} of {len(latest)} shipments. Select a row or map pin to open its details.")
    st.dataframe(
        visible[["shipment_id", "product", "vehicle_id", "risk", "weather_risk", "temperature_c", "location", "reported_at"]],
        column_config={
            "shipment_id": "Shipment",
            "product": "Product",
            "vehicle_id": "Vehicle",
            "risk": "Cargo Risk",
            "weather_risk": "Weather Risk",
            "temperature_c": st.column_config.NumberColumn("Temp.", format="%.1f °C"),
            "location": "Last location",
            "reported_at": "Last reported",
        },
        hide_index=True,
        key=queue_key,
        on_select=select_row,
        selection_mode="single-row",
        selection_default={"selection": {"rows": [visible.index.get_loc(st.session_state[SELECTED_SHIPMENT])]}},
    )

    map_col, detail_col = st.columns([1, 1])
    with map_col:
        st.subheader("Last reported locations")
        st.caption("Pin color indicates cargo risk.")
        pins = visible[[
            "shipment_id", "product", "risk", "weather_risk", "location", "reported_at", "latitude", "longitude",
        ]].copy()
        pins["color"] = pins["risk"].map(RISK_COLORS)
        deck = pdk.Deck(
            layers=[pdk.Layer(
                "ScatterplotLayer",
                id=MAP_LAYER_ID,
                data=pins.to_dict("records"),
                get_position="[longitude, latitude]",
                get_fill_color="color",
                get_line_color=[246, 248, 252],
                stroked=True,
                line_width_min_pixels=1,
                radius_min_pixels=9,
                radius_max_pixels=14,
                pickable=True,
                auto_highlight=True,
            )],
            initial_view_state=pdk.ViewState(latitude=33.98, longitude=-117.75, zoom=7.25),
            map_style="dark",
            tooltip={"text": "{shipment_id} · {product}\nCargo: {risk}\nWeather: {weather_risk}\n{location}\n{reported_at}"},
        )
        st.pydeck_chart(deck, key=map_key, on_select=select_pin, height=390)

    shipment = visible.loc[st.session_state[SELECTED_SHIPMENT]]
    with detail_col:
        st.subheader(f"Shipment {shipment.shipment_id}")
        st.markdown(f"**{shipment['product']}** · {shipment.vehicle_id}")
        st.caption(f"Last reported in {shipment.location} ({shipment.latitude:.4f}, {shipment.longitude:.4f}) · {shipment.reported_at}")
        st.metric("Latest temperature", f"{shipment.temperature_c:.1f} °C")
        st.markdown(f"**Cargo Risk · {shipment.risk}**  \n{shipment.risk_reason}")
        actions = " ".join(item["action"] for item in recommended_actions(shipment))
        st.markdown(f"**Cargo action**  \n{actions}")
        st.markdown(f"**Weather Risk · {shipment.weather_risk}**  \n{shipment.weather_reason}")
        if pd.notna(shipment.weather_at):
            weather_at = pd.Timestamp(shipment.weather_at).strftime("%d %b %Y, %H:%M UTC")
            weather_details = [weather_at, WEATHER_SOURCE]
            if pd.notna(shipment.outdoor_temperature_c):
                weather_details.append(f"Outdoor temp {shipment.outdoor_temperature_c:g} °C")
            if pd.notna(shipment.wind_gust_kmh):
                weather_details.append(f"Gusts {shipment.wind_gust_kmh:g} km/h")
            st.caption(" · ".join(weather_details))
        st.button("Ask about this shipment", on_click=on_ask, args=(shipment.shipment_id, replay_at.isoformat()))
        st.caption(f"Allowed range (shaded) · {shipment.min_c:g} to {shipment.max_c:g} °C")
        history = replay[replay["shipment_id"].eq(shipment.shipment_id)]
        st.altair_chart(temperature_chart(history), width="stretch")
