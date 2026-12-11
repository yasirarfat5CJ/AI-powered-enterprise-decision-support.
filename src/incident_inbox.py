import sqlite3

import pandas as pd
import streamlit as st

from src.demo_incidents import detect_incidents, incident_notes, load_incident_tasks, update_incident
from src.demo_replay import select_replay_time
from src.demo_shipments import load_demo_telemetry, recommended_actions


def task_status(task: sqlite3.Row) -> str:
    if task["closed_at"]:
        return "Closed"
    return "In progress" if task["owner"] else "Open"


def render_incident_inbox() -> None:
    st.title("Incident Inbox")
    st.caption("Demo cargo breaches create dispatcher tasks. Ownership and notes are saved locally.")
    telemetry = load_demo_telemetry()
    replay_at = select_replay_time(telemetry, key="incident_replay_time")
    incidents = detect_incidents(telemetry[telemetry["observed_at"].le(replay_at)])
    if not incidents:
        st.info("No cargo breaches have been detected by this replay time.")
        return

    tasks = load_incident_tasks(incidents)
    incidents.sort(key=lambda incident: (
        bool(tasks[incident.id]["closed_at"]), incident.recovered is not None, -incident.first_breach.observed_at.value,
    ))
    by_id = {incident.id: incident for incident in incidents}
    labels = {
        incident.id: f"{incident.first_breach.shipment_id} · {incident.first_breach['product']} · "
        f"{incident.first_breach.reported_at} · {task_status(tasks[incident.id])}"
        for incident in incidents
    }

    preferred_shipment = st.session_state.pop("inbox_shipment", None)
    if preferred_shipment:
        for incident in incidents:
            if incident.first_breach.shipment_id == preferred_shipment:
                st.session_state.selected_incident = incident.id
                break
    if st.session_state.get("selected_incident") not in by_id:
        st.session_state.selected_incident = incidents[0].id
    incident_id = st.selectbox("Incident", by_id, format_func=labels.__getitem__, key="selected_incident")
    incident = by_id[incident_id]
    task = tasks[incident_id]
    first = incident.first_breach
    latest = incident.latest

    st.subheader(f"{first['product']} · {first.shipment_id}")
    st.caption(f"Vehicle {first.vehicle_id} · {task_status(task)} · Owner: {task['owner'] or 'Unassigned'}")
    st.write(f"**First detected breach** · {first.temperature_c:g} °C in {first.location} · {first.reported_at}")
    st.write(f"**Latest incident reading** · {latest.temperature_c:g} °C in {latest.location} · {latest.reported_at}")
    if incident.recovered is None:
        actions = " ".join(item["action"] for item in recommended_actions(latest))
        st.write(f"**Recommended action** · {actions}")
    else:
        st.success(f"Back in range at {latest.temperature_c:g} °C · {latest.reported_at}")

    st.subheader("Dispatcher notes")
    for note in incident_notes(incident_id):
        recorded_at = pd.Timestamp(note["recorded_at"]).strftime("%d %b %Y, %H:%M UTC")
        st.caption(f"{note['author']} · {recorded_at}")
        st.text(note["note"])

    if task["closed_at"]:
        closed_at = pd.Timestamp(task["closed_at"]).strftime("%d %b %Y, %H:%M UTC")
        st.caption(f"Closed {closed_at}")
        return

    with st.form(f"incident_update:{incident_id}:{task['revision']}"):
        owner = st.text_input("Assigned dispatcher", value=task["owner"], max_chars=100)
        note = st.text_area("Action taken", placeholder="Called the driver to restart cooling", max_chars=2000)
        if incident.recovered is None:
            st.caption("The task can close after a reading confirms the cargo is back in range.")
        save_column, close_column = st.columns(2)
        save = save_column.form_submit_button("Save update", type="primary")
        close = close_column.form_submit_button("Close incident", disabled=incident.recovered is None)

    if save or close:
        try:
            update_incident(incident, task["revision"], owner, note, close=close)
        except ValueError as error:
            st.error(str(error))
        else:
            st.rerun()
