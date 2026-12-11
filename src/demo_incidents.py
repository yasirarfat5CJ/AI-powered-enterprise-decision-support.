import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


INCIDENT_DB = Path(__file__).resolve().parents[1] / "data" / "cache" / "demo_incidents.sqlite3"


@dataclass
class CargoIncident:
    id: str
    first_breach: pd.Series
    latest: pd.Series
    recovered: pd.Series | None = None


def detect_incidents(telemetry: pd.DataFrame) -> list[CargoIncident]:
    incidents = []
    for shipment_id, history in telemetry.sort_values("observed_at").groupby("shipment_id", sort=False):
        current = None
        for _, reading in history.iterrows():
            if current is None:
                if reading.risk == "High Risk":
                    incident_id = f"{shipment_id}/{reading.observed_at.isoformat()}"
                    current = CargoIncident(incident_id, reading, reading)
                    incidents.append(current)
                continue

            current.latest = reading
            if reading.min_c <= reading.temperature_c <= reading.max_c:
                current.recovered = reading
                current = None

    return incidents


@contextmanager
def incident_database():
    INCIDENT_DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(INCIDENT_DB)) as connection:
        connection.row_factory = sqlite3.Row
        with connection:
            connection.executescript("""
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS incident_tasks (
                    incident_id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL DEFAULT '',
                    closed_at TEXT,
                    revision INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS incident_notes (
                    id INTEGER PRIMARY KEY,
                    incident_id TEXT NOT NULL REFERENCES incident_tasks(incident_id),
                    author TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    note TEXT NOT NULL
                );
            """)
            yield connection


def load_incident_tasks(incidents: list[CargoIncident]) -> dict[str, sqlite3.Row]:
    with incident_database() as connection:
        connection.executemany(
            "INSERT OR IGNORE INTO incident_tasks (incident_id) VALUES (?)",
            [(incident.id,) for incident in incidents],
        )
        return {row["incident_id"]: row for row in connection.execute("SELECT * FROM incident_tasks")}


def incident_notes(incident_id: str) -> list[sqlite3.Row]:
    with incident_database() as connection:
        return connection.execute(
            "SELECT author, recorded_at, note FROM incident_notes WHERE incident_id = ? ORDER BY id",
            (incident_id,),
        ).fetchall()


def update_incident(incident: CargoIncident, revision: int, owner: str, note: str, *, close: bool) -> None:
    owner, note = owner.strip(), note.strip()
    if not owner:
        raise ValueError("Enter the dispatcher's name to take ownership.")
    if close and incident.recovered is None:
        raise ValueError("A reading within the product’s allowed range is required before closing.")

    recorded_at = datetime.now(UTC).isoformat(timespec="seconds")
    with incident_database() as connection:
        updated = connection.execute(
            """UPDATE incident_tasks SET owner = ?, closed_at = ?, revision = revision + 1
               WHERE incident_id = ? AND revision = ? AND closed_at IS NULL""",
            (owner, recorded_at if close else None, incident.id, revision),
        )
        if updated.rowcount != 1:
            raise ValueError("This incident changed in another session. Refresh the inbox and try again.")
        if note:
            connection.execute(
                "INSERT INTO incident_notes (incident_id, author, recorded_at, note) VALUES (?, ?, ?, ?)",
                (incident.id, owner, recorded_at, note),
            )
