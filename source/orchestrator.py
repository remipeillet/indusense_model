"""Ingestion orchestrator built as a Chain of Responsibility.

The chain reads the CSV files in ``source/``, parses each row into the
SQLAlchemy bronze models and persists them to the database. Each link only
knows about the next one, so steps can be reordered or extended without
touching the others.
"""

from __future__ import annotations

import csv
import os
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from source.models import (
    Base,
    BronzeIncidentRaw,
    BronzeTelemetryRaw,
    IngestionBatch,
    IngestionStatus,
)
from sqlalchemy import URL, BigInteger, Float, Integer, create_engine
from sqlalchemy.orm import Session, sessionmaker

DATA_DIR = Path(__file__).parent.parent / "datas"


# --------------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------------- #
def get_url() -> URL:
    """Build the database URL from the .env file (same defaults as alembic)."""
    load_dotenv()
    return URL.create(
        "postgresql+psycopg",
        username=os.getenv("DB_USER", "dbuser"),
        password=os.getenv("DB_PASSWORD", "dbpassword"),
        host="localhost",
        port=int(os.getenv("DB_PORT", "5432")),
        database=os.getenv("DB_NAME", "db"),
    )


# --------------------------------------------------------------------------- #
# Context passed along the chain
# --------------------------------------------------------------------------- #
@dataclass
class IngestionContext:
    """State carried from one handler to the next for a single CSV file."""

    source: Path
    model: type[Base]
    # CSV column name -> model attribute name
    column_map: dict[str, str]
    session: Session
    ingestion_batch_id: uuid.UUID
    # model attributes whose tuple must be unique within the file; a repeated
    # combination is flagged as a duplicate (parse_ok=False, reject_reason).
    dedup_on: tuple[str, ...] | None = None

    rows: list[dict[str, str]] = field(default_factory=list)
    records: list[Base] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Chain of Responsibility
# --------------------------------------------------------------------------- #
class BronzeHandler(ABC):
    """Base link of the chain."""

    def __init__(self) -> None:
        self._next: BronzeHandler | None = None

    def set_next(self, handler: "BronzeHandler") -> "BronzeHandler":
        self._next = handler
        return handler

    def handle(self, context: IngestionContext) -> IngestionContext:
        self.process(context)
        if self._next is not None:
            return self._next.handle(context)
        return context

    @abstractmethod
    def process(self, context: IngestionContext) -> None: ...


class BronzeReadCsvHandler(BronzeHandler):
    """Read every row of the CSV file into the context."""

    def process(self, context: IngestionContext) -> None:
        with context.source.open(newline="", encoding="utf-8") as fh:
            context.rows = list(csv.DictReader(fh))
        print(f"[read]  {context.source.name}: {len(context.rows)} rows")


class BronzeParseHandler(BronzeHandler):
    """Turn each CSV row into an ORM instance.

    Values are coerced to the column's Python type (empty strings become NULL);
    the model validators flip ``parse_ok``/``reject_reason`` when a raw value is
    out of range.
    """

    @staticmethod
    def _coerce(value: str | None, col_type: object):
        if value is None or value == "":
            return None
        if isinstance(col_type, (BigInteger, Integer)):
            return int(value)
        if isinstance(col_type, Float):
            return float(value)
        return value

    def process(self, context: IngestionContext) -> None:
        columns = context.model.__table__.columns
        seen: set[tuple] = set()
        for row_number, row in enumerate(context.rows, start=1):
            attrs: dict[str, object] = {
                "ingestion_batch_id": context.ingestion_batch_id,
                "row_number": row_number,
            }
            for csv_col, attr in context.column_map.items():
                attrs[attr] = self._coerce(row.get(csv_col), columns[attr].type)
            record = context.model(**attrs)

            if context.dedup_on:
                key = tuple(getattr(record, attr) for attr in context.dedup_on)
                if key in seen:
                    setattr(record, "parse_ok", False)
                    setattr(record, "reject_reason", "doublon")
                else:
                    seen.add(key)

            context.records.append(record)
        print(f"[parse] {context.source.name}: {len(context.records)} records")


class BronzePersistHandler(BronzeHandler):
    """Save the parsed records to the database."""

    def process(self, context: IngestionContext) -> None:
        context.session.add_all(context.records)
        context.session.flush()
        rejected = sum(
            1 for r in context.records if getattr(r, "parse_ok", True) is False
        )
        print(
            f"[save]  {context.source.name}: {len(context.records)} saved "
            f"({rejected} rejected)"
        )


def build_chain() -> BronzeHandler:
    """Wire the chain: read -> parse -> persist."""
    head = BronzeReadCsvHandler()
    head.set_next(BronzeParseHandler()).set_next(BronzePersistHandler())
    return head


# --------------------------------------------------------------------------- #
# Job definitions: which CSV maps to which model
# --------------------------------------------------------------------------- #
INCIDENT_COLUMN_MAP = {
    "incident_id": "incident_id_raw",
    "date": "date_raw",
    "time": "time_raw",
    "operator_name": "operator_name_raw",
    "machine_id": "machine_id_raw",
    "severity": "severity_raw",
    "operator_badge": "operator_badge_raw",
    "comment": "comment_raw",
    "shift": "shift_raw",
    "type_surchauffe": "type_surchauffe_raw",
    "type_baisse_pression": "type_baisse_pression_raw",
    "type_vibration": "type_vibration_raw",
    "type_bruit_mecanique": "type_bruit_mecanique_raw",
    "type_surconsommation": "type_surconsommation_raw",
    "type_blocage_mecanique": "type_blocage_mecanique_raw",
    "type_alarme_capteur": "type_alarme_capteur_raw",
    "type_arret_urgence": "type_arret_urgence_raw",
    "type_defaut_qualite": "type_defaut_qualite_raw",
}

TELEMETRY_COLUMN_MAP = {
    "machine_id": "machine_id_raw",
    "timestamp": "timestamp_raw",
    "temperature_c": "temperature_c_raw",
    "pressure_bar": "pressure_bar_raw",
    "voltage_mean_v": "voltage_mean_v_raw",
    "rotation_mean_rpm": "rotation_rpm_raw",
    "pieces_produced": "pieces_produced_raw",
}

# (filename, model, column_map, dedup_on)
JOBS = [
    ("releves_incidents.csv", BronzeIncidentRaw, INCIDENT_COLUMN_MAP, None),
    (
        "telemetry.csv",
        BronzeTelemetryRaw,
        TELEMETRY_COLUMN_MAP,
        ("machine_id_raw", "timestamp_raw"),
    ),
]


def main() -> None:
    engine = create_engine(get_url())
    SessionLocal = sessionmaker(bind=engine)

    chain = build_chain()

    with SessionLocal() as session:
        batch = IngestionBatch(
            status=IngestionStatus.RUNNING,
            started_at=datetime.now(timezone.utc),
        )
        session.add(batch)
        session.flush()  # assign batch id before referencing it

        for filename, model, column_map, dedup_on in JOBS:
            context = IngestionContext(
                source=DATA_DIR / filename,
                model=model,
                column_map=column_map,
                session=session,
                ingestion_batch_id=batch.ingestion_batch_id,
                dedup_on=dedup_on,
            )
            chain.handle(context)

            rejected = sum(
                1 for r in context.records if getattr(r, "parse_ok", True) is False
            )
            batch.rows_read += len(context.rows)
            batch.rows_loaded += len(context.records) - rejected
            batch.rows_rejected += rejected

        batch.status = IngestionStatus.COMPLETED
        batch.finished_at = datetime.now(timezone.utc)
        session.commit()
        print(
            f"[done]  ingestion_batch_id={batch.ingestion_batch_id} "
            f"read={batch.rows_read} loaded={batch.rows_loaded} "
            f"rejected={batch.rows_rejected}"
        )


if __name__ == "__main__":
    main()
