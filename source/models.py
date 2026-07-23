
from datetime import datetime, date, time
import decimal
import enum
from time import strptime
import uuid

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Identity,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    Time,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, validates

from source.base import Base, TimestampMixin



class Machine(Base):
    __tablename__ = "machine"
    __table_args__ = (
        CheckConstraint("max_daily_capacity > 0", name="machine_max_daily_capacity_check"),
        CheckConstraint(
            "max_hourly_capacity_pieces > 0",
            name="machine_max_hourly_capacity_pieces_check",
        ),
        CheckConstraint(
            "criticality IN ('LOW','MEDIUM','HIGH')", name="machine_criticality_check"
        ),
        Index("idx_machine_line", "production_line"),
        Index("idx_machine_location", "location"),
    )

    machine_code: Mapped[str] = mapped_column(String(16), primary_key=True)
    commissioning_date: Mapped[date] = mapped_column(Date)
    max_daily_capacity: Mapped[int] = mapped_column(Integer)
    max_hourly_capacity_pieces: Mapped[int] = mapped_column(Integer)
    model: Mapped[str] = mapped_column(String(32))
    production_line: Mapped[str] = mapped_column(String(16))
    location: Mapped[str] = mapped_column(String(16))
    criticality: Mapped[str] = mapped_column(String(8))
    is_active: Mapped[bool] = mapped_column(Boolean, server_default=func.true())
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Maintenance(Base):
    __tablename__ = "maintenance"
    __table_args__ = (
        CheckConstraint(
            "maintenance_type IN ('proactive','reactive')",
            name="maintenance_maintenance_type_check",
        ),
        CheckConstraint("duration_hours > 0", name="maintenance_duration_hours_check"),
        Index("idx_maintenance_machine_time", "machine_code", "maintenance_at"),
        Index("idx_maintenance_type", "maintenance_type"),
    )

    maintenance_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    machine_code: Mapped[str] = mapped_column(
        String(16),
        ForeignKey("machine.machine_code", ondelete="RESTRICT"),
    )
    maintenance_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    maintenance_type: Mapped[str] = mapped_column(String(16))
    action_type: Mapped[str] = mapped_column(String(32))
    component: Mapped[str] = mapped_column(String(64))
    description: Mapped[str] = mapped_column(Text)
    related_incident_id: Mapped[str | None] = mapped_column(String(16))
    duration_hours: Mapped[decimal.Decimal] = mapped_column(Numeric(6, 2))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


def _pg_enum(enum_cls: type, *, name: str) -> Enum:
    # SQLAlchemy defaults to member names (RUNNING, TRAIN…) for native enums;
    # values_callable forces it to use the Python values (running, train…)
    # which match what the Alembic migration stored in PostgreSQL.
    return Enum(enum_cls, name=name, values_callable=lambda x: [e.value for e in x])


class IngestionStatus(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PARTIAL = "partial"
    

class IngestionBatch(TimestampMixin, Base):
    __tablename__ = "ingestion_batch"

    ingestion_batch_id : Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    executed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    rows_read: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rows_loaded: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rows_rejected: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[IngestionStatus] = mapped_column(
        _pg_enum(IngestionStatus, name="ingestion_status"),
        nullable=False,
        default=IngestionStatus.PENDING,
    )


### Bronze

class BronzeTelemetryRaw(Base):
    __tablename__ = "bronze_telemetry_raw"

    telemetry_raw_id: Mapped[int] = mapped_column(
        BigInteger, Identity(), primary_key=True
    )
    ingestion_batch_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("ingestion_batch.ingestion_batch_id")
    )
    row_number: Mapped[int] = mapped_column(Integer)
    machine_id_raw: Mapped[str] = mapped_column(String)
    timestamp_raw: Mapped[str | None] = mapped_column(String)
    temperature_c_raw: Mapped[str | None] = mapped_column(String)
    pressure_bar_raw: Mapped[str | None] = mapped_column(String)
    voltage_mean_v_raw: Mapped[str | None] = mapped_column(String)
    rotation_rpm_raw: Mapped[str | None] = mapped_column(String)
    pieces_produced_raw: Mapped[str | None] = mapped_column(String)

    parse_ok: Mapped[bool] = mapped_column(Boolean, default=True)
    reject_reason: Mapped[str | None] = mapped_column(String)

    @validates("timestamp_raw")
    def validate_timestamp_raw(self, key, value):
        if value is not None:
            try:
                strptime(value, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                self.parse_ok = False
                self.reject_reason = (
                    f"timestamp_raw must match 'YYYY-MM-DD HH:MM:SS', got {value}"
                )
        return value

    @validates(
        "pressure_bar_raw",
        "voltage_mean_v_raw",
        "rotation_rpm_raw",
    )
    def validate_positive_raw(self, key, value):
        if value is not None:
            try:
                number = float(value)
            except ValueError:
                self.parse_ok = False
                self.reject_reason = f"{key} must be numeric, got {value}"
            else:
                if number < 0:
                    self.parse_ok = False
                    self.reject_reason = f"{key} must be positive, got {value}"
        return value

    @validates("temperature_c_raw")
    def validate_temperature_c_raw(self, key, value):
        if value is not None:
            try:
                number = float(value)
            except ValueError:
                self.parse_ok = False
                self.reject_reason = f"temperature_c_raw must be numeric, got {value}"
            else:
                if number < -273.15:
                    self.parse_ok = False
                    self.reject_reason = (
                        f"temperature_c_raw must be >= -273.15, got {value}"
                    )
        return value

    @validates("pieces_produced_raw")
    def validate_pieces_produced_raw(self, key, value):
        if value is not None and not value.isdigit():
            self.parse_ok = False
            self.reject_reason = (
                f"pieces_produced_raw must contain only digits, got {value}"
            )
        return value


class BronzeIncidentRaw(Base):


    __tablename__ = "bronze_incident_raw"

    incident_raw_id: Mapped[int] = mapped_column(
        BigInteger, Identity(), primary_key=True
    )
    ingestion_batch_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("ingestion_batch.ingestion_batch_id")
    )
    row_number: Mapped[int] = mapped_column(Integer)

    incident_id_raw: Mapped[str | None] = mapped_column(String)
    date_raw: Mapped[str | None] = mapped_column(String)
    time_raw: Mapped[str | None] = mapped_column(String)
    operator_name_raw: Mapped[str | None] = mapped_column(String)
    machine_id_raw: Mapped[str | None] = mapped_column(String)
    severity_raw: Mapped[int | None] = mapped_column(Integer)
    operator_badge_raw: Mapped[str | None] = mapped_column(String)
    comment_raw: Mapped[str | None] = mapped_column(String)
    shift_raw: Mapped[str | None] = mapped_column(String)
    type_surchauffe_raw: Mapped[str | None] = mapped_column(String)
    type_baisse_pression_raw: Mapped[str | None] = mapped_column(String)
    type_vibration_raw: Mapped[str | None] = mapped_column(String)
    type_bruit_mecanique_raw: Mapped[str | None] = mapped_column(String)
    type_surconsommation_raw: Mapped[str | None] = mapped_column(String)
    type_blocage_mecanique_raw: Mapped[str | None] = mapped_column(String)
    type_alarme_capteur_raw: Mapped[str | None] = mapped_column(String)
    type_arret_urgence_raw: Mapped[str | None] = mapped_column(String)
    type_defaut_qualite_raw: Mapped[str | None] = mapped_column(String)

    parse_ok: Mapped[bool] = mapped_column(Boolean, default=True)
    reject_reason: Mapped[str | None] = mapped_column(String)

    @validates("severity_raw")
    def validate_severity_raw(self, key, value):
        if value is not None and not 1 <= value <= 5:
            self.parse_ok = False
            self.reject_reason = f"severity_raw must be between 1 and 5 inclusive, got {value}"
        return value

    @validates("shift_raw")
    def validate_shift_raw(self, key, value):
        if value is not None and value not in ("matin", "apres-midi", "nuit"):
            self.parse_ok = False
            self.reject_reason = f"shift_raw must be 'matin', 'apres-midi' or 'nuit', got {value}"
        return value

    @validates(
        "type_surchauffe_raw",
        "type_baisse_pression_raw",
        "type_vibration_raw",
        "type_bruit_mecanique_raw",
        "type_surconsommation_raw",
        "type_blocage_mecanique_raw",
        "type_alarme_capteur_raw",
        "type_arret_urgence_raw",
        "type_defaut_qualite_raw",
    )
    def validate_type_raw(self, key, value):
        if value is not None and value not in ("0", "1", 0, 1):
            self.parse_ok = False
            self.reject_reason = f"{key} must be '0' or '1', got {value}"
        return value

    @validates("date_raw")
    def validate_date_raw(self, key, value):
        if value is not None:
            try:
                datetime.strptime(value, "%Y-%m-%d")
            except ValueError:
                self.parse_ok = False
                self.reject_reason = f"date_raw must match 'YYYY-MM-DD', got {value}"
        return value

    @validates("time_raw")
    def validate_time_raw(self, key, value):
        if value is not None:
            try:
                datetime.strptime(value, "%H:%M")
            except ValueError:
                self.parse_ok = False
                self.reject_reason = f"time_raw must match 'HH:MM', got {value}"
        return value


### Silver 
class SilverTelemetry(Base):
    __tablename__ = "silver_telemetry"

    telemetry_id: Mapped[int] = mapped_column(
        BigInteger, Identity(), primary_key=True
    )
    ingestion_batch_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("ingestion_batch.ingestion_batch_id")
    )
    row_number: Mapped[int] = mapped_column(Integer)
    machine_id: Mapped[str] = mapped_column(
        ForeignKey("machine.machine_code")
    )
    timestamp: Mapped[datetime | None] = mapped_column(DateTime)
    temperature_c: Mapped[float | None] = mapped_column(Float)
    pressure_bar: Mapped[float | None] = mapped_column(Float)
    voltage_mean_v: Mapped[float | None] = mapped_column(Float)
    rotation_rpm: Mapped[float | None] = mapped_column(Float)
    pieces_produced: Mapped[int | None] = mapped_column(BigInteger)


class SilverIncident(Base):


    __tablename__ = "silver_incident"

    incident_id: Mapped[int] = mapped_column(
        BigInteger, Identity(), primary_key=True
    )
    ingestion_batch_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("ingestion_batch.ingestion_batch_id")
    )
    row_number: Mapped[int] = mapped_column(Integer)

    occurred_at: Mapped[datetime | None] = mapped_column(DateTime)
    operator_name: Mapped[str | None] = mapped_column(String)
    machine: Mapped[str | None] = mapped_column(
        ForeignKey("machine.machine_code")
    )
    severity: Mapped[int | None] = mapped_column(Integer)
    operator_badge: Mapped[str | None] = mapped_column(String)
    comment: Mapped[str | None] = mapped_column(String)
    shift: Mapped[str | None] = mapped_column(String)
    is_label_event: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    type_surchauffe: Mapped[bool | None] = mapped_column(Boolean)
    type_baisse_pression: Mapped[bool | None] = mapped_column(Boolean)
    type_vibration: Mapped[bool | None] = mapped_column(Boolean)
    type_bruit_mecanique: Mapped[bool | None] = mapped_column(Boolean)
    type_surconsommation: Mapped[bool | None] = mapped_column(Boolean)
    type_blocage_mecanique: Mapped[bool | None] = mapped_column(Boolean)
    type_alarme_capteur: Mapped[bool | None] = mapped_column(Boolean)
    type_arret_urgence: Mapped[bool | None] = mapped_column(Boolean)
    type_defaut_qualite: Mapped[bool | None] = mapped_column(Boolean)


### Gold
class GoldMachineHourly(Base):
    """Hourly per-machine feature row with trailing-window aggregates."""

    __tablename__ = "gold_machine_hourly"
    __table_args__ = (
        UniqueConstraint("machine_code", "bucket_ts", name="uq_gold_machine_hourly_machine_bucket"),
        Index("idx_gold_machine_hourly_bucket", "bucket_ts"),
    )

    gold_machine_hourly_id: Mapped[int] = mapped_column(
        BigInteger, Identity(), primary_key=True
    )
    ingestion_batch_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("ingestion_batch.ingestion_batch_id")
    )
    machine_code: Mapped[str] = mapped_column(
        ForeignKey("machine.machine_code")
    )
    bucket_ts: Mapped[datetime] = mapped_column(DateTime)
    # span covered by the trailing feature windows: (windows_start, windows_end]
    windows_start: Mapped[datetime | None] = mapped_column(DateTime)
    windows_end: Mapped[datetime | None] = mapped_column(DateTime)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    # --- sensor aggregates: mean / std(pop) / max over trailing 6h, 12h, 24h ---
    temperature_c_mean_6h: Mapped[float | None] = mapped_column(Float)
    temperature_c_std_6h: Mapped[float | None] = mapped_column(Float)
    temperature_c_max_6h: Mapped[float | None] = mapped_column(Float)
    temperature_c_mean_12h: Mapped[float | None] = mapped_column(Float)
    temperature_c_std_12h: Mapped[float | None] = mapped_column(Float)
    temperature_c_max_12h: Mapped[float | None] = mapped_column(Float)
    temperature_c_mean_24h: Mapped[float | None] = mapped_column(Float)
    temperature_c_std_24h: Mapped[float | None] = mapped_column(Float)
    temperature_c_max_24h: Mapped[float | None] = mapped_column(Float)
    pressure_bar_mean_6h: Mapped[float | None] = mapped_column(Float)
    pressure_bar_std_6h: Mapped[float | None] = mapped_column(Float)
    pressure_bar_max_6h: Mapped[float | None] = mapped_column(Float)
    pressure_bar_mean_12h: Mapped[float | None] = mapped_column(Float)
    pressure_bar_std_12h: Mapped[float | None] = mapped_column(Float)
    pressure_bar_max_12h: Mapped[float | None] = mapped_column(Float)
    pressure_bar_mean_24h: Mapped[float | None] = mapped_column(Float)
    pressure_bar_std_24h: Mapped[float | None] = mapped_column(Float)
    pressure_bar_max_24h: Mapped[float | None] = mapped_column(Float)
    voltage_mean_v_mean_6h: Mapped[float | None] = mapped_column(Float)
    voltage_mean_v_std_6h: Mapped[float | None] = mapped_column(Float)
    voltage_mean_v_max_6h: Mapped[float | None] = mapped_column(Float)
    voltage_mean_v_mean_12h: Mapped[float | None] = mapped_column(Float)
    voltage_mean_v_std_12h: Mapped[float | None] = mapped_column(Float)
    voltage_mean_v_max_12h: Mapped[float | None] = mapped_column(Float)
    voltage_mean_v_mean_24h: Mapped[float | None] = mapped_column(Float)
    voltage_mean_v_std_24h: Mapped[float | None] = mapped_column(Float)
    voltage_mean_v_max_24h: Mapped[float | None] = mapped_column(Float)
    rotation_rpm_mean_6h: Mapped[float | None] = mapped_column(Float)
    rotation_rpm_std_6h: Mapped[float | None] = mapped_column(Float)
    rotation_rpm_max_6h: Mapped[float | None] = mapped_column(Float)
    rotation_rpm_mean_12h: Mapped[float | None] = mapped_column(Float)
    rotation_rpm_std_12h: Mapped[float | None] = mapped_column(Float)
    rotation_rpm_max_12h: Mapped[float | None] = mapped_column(Float)
    rotation_rpm_mean_24h: Mapped[float | None] = mapped_column(Float)
    rotation_rpm_std_24h: Mapped[float | None] = mapped_column(Float)
    rotation_rpm_max_24h: Mapped[float | None] = mapped_column(Float)

    # --- incident aggregates over trailing 6h, 12h, 24h ---
    incident_count_6h: Mapped[int] = mapped_column(Integer, default=0)
    incident_count_12h: Mapped[int] = mapped_column(Integer, default=0)
    incident_count_24h: Mapped[int] = mapped_column(Integer, default=0)
    severity_max_6h: Mapped[int | None] = mapped_column(Integer)
    severity_max_12h: Mapped[int | None] = mapped_column(Integer)
    severity_max_24h: Mapped[int | None] = mapped_column(Integer)
    type_surchauffe_count_6h: Mapped[int] = mapped_column(Integer, default=0)
    type_surchauffe_count_12h: Mapped[int] = mapped_column(Integer, default=0)
    type_surchauffe_count_24h: Mapped[int] = mapped_column(Integer, default=0)
    type_baisse_pression_count_6h: Mapped[int] = mapped_column(Integer, default=0)
    type_baisse_pression_count_12h: Mapped[int] = mapped_column(Integer, default=0)
    type_baisse_pression_count_24h: Mapped[int] = mapped_column(Integer, default=0)
    type_vibration_count_6h: Mapped[int] = mapped_column(Integer, default=0)
    type_vibration_count_12h: Mapped[int] = mapped_column(Integer, default=0)
    type_vibration_count_24h: Mapped[int] = mapped_column(Integer, default=0)
    type_bruit_mecanique_count_6h: Mapped[int] = mapped_column(Integer, default=0)
    type_bruit_mecanique_count_12h: Mapped[int] = mapped_column(Integer, default=0)
    type_bruit_mecanique_count_24h: Mapped[int] = mapped_column(Integer, default=0)
    type_surconsommation_count_6h: Mapped[int] = mapped_column(Integer, default=0)
    type_surconsommation_count_12h: Mapped[int] = mapped_column(Integer, default=0)
    type_surconsommation_count_24h: Mapped[int] = mapped_column(Integer, default=0)
    type_blocage_mecanique_count_6h: Mapped[int] = mapped_column(Integer, default=0)
    type_blocage_mecanique_count_12h: Mapped[int] = mapped_column(Integer, default=0)
    type_blocage_mecanique_count_24h: Mapped[int] = mapped_column(Integer, default=0)
    type_alarme_capteur_count_6h: Mapped[int] = mapped_column(Integer, default=0)
    type_alarme_capteur_count_12h: Mapped[int] = mapped_column(Integer, default=0)
    type_alarme_capteur_count_24h: Mapped[int] = mapped_column(Integer, default=0)
    type_arret_urgence_count_6h: Mapped[int] = mapped_column(Integer, default=0)
    type_arret_urgence_count_12h: Mapped[int] = mapped_column(Integer, default=0)
    type_arret_urgence_count_24h: Mapped[int] = mapped_column(Integer, default=0)
    type_defaut_qualite_count_6h: Mapped[int] = mapped_column(Integer, default=0)
    type_defaut_qualite_count_12h: Mapped[int] = mapped_column(Integer, default=0)
    type_defaut_qualite_count_24h: Mapped[int] = mapped_column(Integer, default=0)

    # --- maintenance features (relative to bucket_ts) ---
    days_since_last_maintenance: Mapped[int | None] = mapped_column(Integer)
    maintenance_count_30d: Mapped[int] = mapped_column(Integer, default=0)

    # --- forward-looking labels: any incident in (bucket_ts, bucket_ts + W] ---
    # NULL when the forward window extends beyond the observed data horizon.
    label_incident_next_6h: Mapped[bool | None] = mapped_column(Boolean)
    label_incident_next_12h: Mapped[bool | None] = mapped_column(Boolean)
    label_incident_next_24h: Mapped[bool | None] = mapped_column(Boolean)
    label_incident_next_48h: Mapped[bool | None] = mapped_column(Boolean)

    # train/test partition assigned by the gold orchestrator's split step.
    # Chronological split: 'train' on the earliest buckets, 'test' on the most
    # recent ones. NULL until the split step has run.
    split_set: Mapped[str | None] = mapped_column(String(8))