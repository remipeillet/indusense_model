"""Bronze -> Silver orchestrator built as a Chain of Responsibility.

The chain reads the validated bronze rows from the database, cleans/types them
into the silver models and persists them. Personally identifiable columns
(``operator_name``, ``operator_badge``) are pseudonymised on the way.

By default only the most recent ingestion batch is promoted (the bronze tables
are append-only and may hold several identical batches), and only rows that
passed bronze validation (``parse_ok = True``).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import os
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy import create_engine

from source.models import (
    Base,
    BronzeIncidentRaw,
    BronzeTelemetryRaw,
    IngestionBatch,
    SilverIncident,
    SilverTelemetry,
)
from source.orchestrator import get_url

# Secret used to salt the pseudonymisation; override in the environment so the
# mapping cannot be reproduced from the source values alone.
ANON_SALT = os.getenv("ANON_SALT", "indusense-4.0")


# --------------------------------------------------------------------------- #
# Cleaning helpers
# --------------------------------------------------------------------------- #
def anonymize(value: str | None) -> str | None:
    """Deterministic, irreversible pseudonym (same input -> same output)."""
    if value is None:
        return None
    digest = hashlib.sha256(f"{ANON_SALT}:{value}".encode()).hexdigest()
    return f"ANON-{digest[:12]}"


def to_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    return value in ("1", 1, True)


def to_float(value: str | None) -> float | None:
    return float(value) if value not in (None, "") else None


def to_int(value: str | None) -> int | None:
    return int(value) if value not in (None, "") else None


def to_datetime(value: str | None) -> datetime.datetime | None:
    return datetime.datetime.strptime(value, "%Y-%m-%d %H:%M:%S") if value else None


def to_occurred_at(
    date_raw: str | None, time_raw: str | None
) -> datetime.datetime | None:
    """Combine the bronze date and time strings into a single datetime."""
    if not date_raw:
        return None
    if time_raw:
        return datetime.datetime.strptime(f"{date_raw} {time_raw}", "%Y-%m-%d %H:%M")
    return datetime.datetime.strptime(date_raw, "%Y-%m-%d")


# --------------------------------------------------------------------------- #
# Bronze -> Silver transforms (one per table)
# --------------------------------------------------------------------------- #
TYPE_COLUMNS = (
    "type_surchauffe",
    "type_baisse_pression",
    "type_vibration",
    "type_bruit_mecanique",
    "type_surconsommation",
    "type_blocage_mecanique",
    "type_alarme_capteur",
    "type_arret_urgence",
    "type_defaut_qualite",
)


def transform_incident(b: BronzeIncidentRaw) -> dict[str, object]:
    attrs: dict[str, object] = {
        "ingestion_batch_id": b.ingestion_batch_id,
        "row_number": b.row_number,
        "occurred_at": to_occurred_at(b.date_raw, b.time_raw),
        "operator_name": anonymize(b.operator_name_raw),
        "machine": b.machine_id_raw,
        "severity": b.severity_raw,
        "operator_badge": anonymize(b.operator_badge_raw),
        "comment": b.comment_raw,
        "shift": b.shift_raw,
        "is_label_event": True,
    }
    for col in TYPE_COLUMNS:
        attrs[col] = to_bool(getattr(b, f"{col}_raw"))
    return attrs


def transform_telemetry(b: BronzeTelemetryRaw) -> dict[str, object]:
    return {
        "ingestion_batch_id": b.ingestion_batch_id,
        "row_number": b.row_number,
        "machine_id": b.machine_id_raw,
        "timestamp": to_datetime(b.timestamp_raw),
        "temperature_c": to_float(b.temperature_c_raw),
        "pressure_bar": to_float(b.pressure_bar_raw),
        "voltage_mean_v": to_float(b.voltage_mean_v_raw),
        "rotation_rpm": to_float(b.rotation_rpm_raw),
        "pieces_produced": to_int(b.pieces_produced_raw),
    }


# --------------------------------------------------------------------------- #
# Context passed along the chain
# --------------------------------------------------------------------------- #
@dataclass
class PromotionContext:
    """State carried from one handler to the next for a single bronze table."""

    bronze_model: type[Base]
    silver_model: type[Base]
    transform: Callable[[object], dict[str, object]]
    session: Session
    # target batch to promote; None means every batch (no filter)
    ingestion_batch_id: uuid.UUID | None

    bronze_rows: list = field(default_factory=list)
    records: list = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Chain of Responsibility
# --------------------------------------------------------------------------- #
class SilverHandler(ABC):
    """Base link of the chain."""

    def __init__(self) -> None:
        self._next: SilverHandler | None = None

    def set_next(self, handler: "SilverHandler") -> "SilverHandler":
        self._next = handler
        return handler

    def handle(self, context: PromotionContext) -> PromotionContext:
        self.process(context)
        if self._next is not None:
            return self._next.handle(context)
        return context

    @abstractmethod
    def process(self, context: PromotionContext) -> None:
        ...


class SilverReadHandler(SilverHandler):
    """Load the validated bronze rows of the target batch from the database."""

    def process(self, context: PromotionContext) -> None:
        model = context.bronze_model
        stmt = select(model).where(model.parse_ok.is_(True))
        if context.ingestion_batch_id is not None:
            stmt = stmt.where(
                model.ingestion_batch_id == context.ingestion_batch_id
            )
        context.bronze_rows = list(context.session.scalars(stmt))
        print(
            f"[read]  {model.__tablename__}: "
            f"{len(context.bronze_rows)} valid rows"
        )


class SilverTransformHandler(SilverHandler):
    """Clean, type and pseudonymise each bronze row into a silver instance."""

    def process(self, context: PromotionContext) -> None:
        for b in context.bronze_rows:
            context.records.append(context.silver_model(**context.transform(b)))
        print(
            f"[transform] {context.silver_model.__tablename__}: "
            f"{len(context.records)} records"
        )


class SilverPersistHandler(SilverHandler):
    """Save the silver records to the database."""

    def process(self, context: PromotionContext) -> None:
        context.session.add_all(context.records)
        context.session.flush()
        print(
            f"[save]  {context.silver_model.__tablename__}: "
            f"{len(context.records)} saved"
        )


def build_chain() -> SilverHandler:
    """Wire the chain: read -> transform -> persist."""
    head = SilverReadHandler()
    head.set_next(SilverTransformHandler()).set_next(SilverPersistHandler())
    return head


# --------------------------------------------------------------------------- #
# Job definitions: which bronze table maps to which silver table
# --------------------------------------------------------------------------- #
# (bronze_model, silver_model, transform)
JOBS = [
    (BronzeIncidentRaw, SilverIncident, transform_incident),
    (BronzeTelemetryRaw, SilverTelemetry, transform_telemetry),
]


def latest_batch_id(session: Session) -> uuid.UUID | None:
    """Return the id of the most recently executed ingestion batch."""
    return session.scalars(
        select(IngestionBatch.ingestion_batch_id)
        .order_by(IngestionBatch.executed_at.desc())
        .limit(1)
    ).first()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Promote bronze rows to the silver tables."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--batch",
        type=uuid.UUID,
        metavar="UUID",
        help="ingestion_batch_id to promote (default: the most recent batch)",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="promote every batch instead of a single one",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    engine = create_engine(get_url())
    SessionLocal = sessionmaker(bind=engine)

    chain = build_chain()

    with SessionLocal() as session:
        if args.all:
            batch_id = None
            print("[batch] promoting all bronze batches")
        else:
            batch_id = args.batch or latest_batch_id(session)
            if batch_id is None:
                print("[done]  no ingestion batch found, nothing to promote")
                return
            print(f"[batch] promoting bronze batch {batch_id}")

        for bronze_model, silver_model, transform in JOBS:
            context = PromotionContext(
                bronze_model=bronze_model,
                silver_model=silver_model,
                transform=transform,
                session=session,
                ingestion_batch_id=batch_id,
            )
            chain.handle(context)

        session.commit()
        target = "all batches" if args.all else f"batch {batch_id}"
        print(f"[done]  promoted {target} to silver")


if __name__ == "__main__":
    main()
