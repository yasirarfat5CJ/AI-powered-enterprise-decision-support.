import pandas as pd
import streamlit as st


def select_replay_time(telemetry: pd.DataFrame, *, key: str) -> pd.Timestamp:
    times = telemetry["observed_at"].drop_duplicates().tolist()
    previous = st.session_state.get("last_shipment_replay")
    replay_at = st.select_slider(
        "Replay as of (UTC)",
        options=times,
        value=previous if previous in times else times[-1],
        format_func=lambda timestamp: timestamp.strftime("%d %b, %H:%M"),
        key=key,
    )
    st.session_state.last_shipment_replay = replay_at
    return replay_at
