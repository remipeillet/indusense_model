"""Silver -> Gold orchestrator built as a Chain of Responsibility.

Builds the ``gold_machine_hourly`` feature table: one row per (machine, hour)
with trailing-window aggregates computed in pandas.

- Sensors (silver_telemetry): mean / std(population) / max over 6h, 12h, 24h.
- Incidents (silver_incident): count, max severity and per-type counts over
  6h, 12h, 24h.
- Maintenance (maintenance): days since the last maintenance and the number of
  maintenances in the trailing 30 days.

All windows are anchored on ``bucket_ts`` and are right-closed: ``(t - W, t]``.
By default only the most recent ingestion batch is processed.
"""
from __future__ import annotations

import argparse
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, sessionmaker

from source.models import GoldMachineHourly, IngestionBatch
from source.orchestrator import get_url

SENSORS = ["temperature_c", "pressure_bar", "voltage_mean_v", "rotation_rpm"]
WINDOWS = [6, 12, 24]
FORWARD_WINDOWS = [6, 12, 24, 48]
# Rows trimmed from each machine's series when building gold:
# - the first WARMUP_HOURS, where the trailing feature windows are not yet full;
# - the last max(FORWARD_WINDOWS) hours, whose forward labels are right-censored.
WARMUP_HOURS = 12
TYPES = [
    "surchauffe", "baisse_pression", "vibration", "bruit_mecanique",
    "surconsommation", "blocage_mecanique", "alarme_capteur",
    "arret_urgence", "defaut_qualite",
]
TYPE_COLS = [f"type_{t}" for t in TYPES]
# Sensor aggregate columns; the only features that can still hold NaN after the
# other fills (telemetry gaps at window edges). Mean-imputed post-split.
SENSOR_FEATURE_COLS = [
    f"{sensor}_{stat}_{w}h"
    for sensor in SENSORS
    for stat in ("mean", "std", "max")
    for w in WINDOWS
]


# --------------------------------------------------------------------------- #
# Feature computation (pandas)
# --------------------------------------------------------------------------- #
def sensor_features(tel: pd.DataFrame) -> pd.DataFrame:
    """mean / std(ddof=0) / max of each sensor over each trailing window."""
    tel = tel.dropna(subset=["timestamp"]).sort_values(["machine_id", "timestamp"])
    indexed = tel.set_index("timestamp")
    out: pd.DataFrame | None = None
    for w in WINDOWS:
        roll = indexed.groupby("machine_id")[SENSORS].rolling(f"{w}h")
        agg = pd.concat(
            {"mean": roll.mean(), "std": roll.std(ddof=0), "max": roll.max()},
            axis=1,
        )
        agg.columns = [f"{sensor}_{stat}_{w}h" for stat, sensor in agg.columns]
        out = agg if out is None else out.join(agg)
    return out  # index: (machine_id, timestamp)


def incident_features(
    inc: pd.DataFrame, buckets: dict[str, pd.DatetimeIndex]
) -> pd.DataFrame:
    """count / max severity / per-type counts over each trailing window."""
    frames = []
    for machine, bucket_hours in buckets.items():
        sub = inc[inc["machine"] == machine]
        start = bucket_hours.min() - pd.Timedelta(hours=max(WINDOWS))
        full = pd.date_range(start, bucket_hours.max(), freq="h")

        if len(sub):
            # ceil to the hour boundary at/after the incident so the hourly
            # rolling window matches (t - W, t] exactly (no look-ahead: an
            # incident at 05:42 belongs to bucket 06:00, not 05:00).
            hourly = sub.assign(hour=sub["occurred_at"].dt.ceil("h"))
            grp = hourly.groupby("hour")
            counts = grp.size().reindex(full, fill_value=0)
            sev = grp["severity"].max().reindex(full)
            types = grp[TYPE_COLS].sum().reindex(full, fill_value=0)
        else:
            counts = pd.Series(0, index=full)
            sev = pd.Series(np.nan, index=full)
            types = pd.DataFrame(0, index=full, columns=TYPE_COLS)

        cols: dict[str, pd.Series] = {}
        for w in WINDOWS:
            win = f"{w}h"
            cols[f"incident_count_{win}"] = counts.rolling(win).sum()
            cols[f"severity_max_{win}"] = sev.rolling(win).max()
            type_roll = types.rolling(win).sum()
            for t in TYPES:
                cols[f"type_{t}_count_{win}"] = type_roll[f"type_{t}"]

        machine_df = pd.DataFrame(cols).loc[bucket_hours]
        machine_df.index = pd.MultiIndex.from_product(
            [[machine], bucket_hours], names=["machine_id", "timestamp"]
        )
        frames.append(machine_df)
    return pd.concat(frames)


def label_features(
    inc: pd.DataFrame,
    buckets: dict[str, pd.DatetimeIndex],
    horizon: pd.Timestamp,
) -> pd.DataFrame:
    """Forward labels: any incident in (bucket_ts, bucket_ts + W].

    Set to None (right-censored) when the forward window extends past the last
    observed timestamp, so 'no incident' is never assumed on unobserved data.
    """
    hour = np.timedelta64(1, "h")
    horizon64 = np.datetime64(horizon)
    frames = []
    for machine, bucket_hours in buckets.items():
        times = np.sort(inc.loc[inc["machine"] == machine, "occurred_at"].values)
        bh = bucket_hours.values
        lo = np.searchsorted(times, bh, side="right")
        cols = {}
        for w in FORWARD_WINDOWS:
            hi = np.searchsorted(times, bh + w * hour, side="right")
            has_incident = (hi - lo) > 0
            censored = (bh + w * hour) > horizon64
            cols[f"label_incident_next_{w}h"] = np.where(censored, None, has_incident)
        frames.append(
            pd.DataFrame(
                cols,
                index=pd.MultiIndex.from_product(
                    [[machine], bucket_hours], names=["machine_id", "timestamp"]
                ),
            )
        )
    return pd.concat(frames)


def maintenance_features(
    maint: pd.DataFrame, buckets: dict[str, pd.DatetimeIndex]
) -> pd.DataFrame:
    """days since last maintenance and maintenance count over trailing 30 days.

    When no maintenance precedes a bucket (left-censored: the machine's
    maintenance history starts after the observation window opens), fall back to
    the days elapsed since the machine's first observed bucket -- a lower bound
    on the true time since last maintenance, rather than a NULL.
    """
    frames = []
    day = np.timedelta64(1, "D")
    for machine, bucket_hours in buckets.items():
        mvals = np.sort(
            maint.loc[maint["machine_code"] == machine, "maintenance_at"].values
        )
        bh = bucket_hours.values
        idx = np.searchsorted(mvals, bh, side="right")
        lo = np.searchsorted(mvals, bh - 30 * day, side="right")

        last = np.where(idx > 0, mvals[np.clip(idx - 1, 0, None)], np.datetime64("NaT"))
        since_last = (bh - last) / day  # NaT->nan where no prior maintenance
        since_start = (bh - bh.min()) / day  # lower-bound proxy for censored rows
        days = np.floor(np.where(idx > 0, since_last, since_start))

        frames.append(
            pd.DataFrame(
                {
                    "days_since_last_maintenance": days,
                    "maintenance_count_30d": (idx - lo),
                },
                index=pd.MultiIndex.from_product(
                    [[machine], bucket_hours], names=["machine_id", "timestamp"]
                ),
            )
        )
    return pd.concat(frames)


# --------------------------------------------------------------------------- #
# Context + Chain of Responsibility
# --------------------------------------------------------------------------- #
@dataclass
class GoldContext:
    session: Session
    ingestion_batch_id: uuid.UUID | None

    telemetry: pd.DataFrame = field(default_factory=pd.DataFrame)
    incidents: pd.DataFrame = field(default_factory=pd.DataFrame)
    maintenance: pd.DataFrame = field(default_factory=pd.DataFrame)
    records: list[dict] = field(default_factory=list)


class GoldHandler(ABC):
    def __init__(self) -> None:
        self._next: GoldHandler | None = None

    def set_next(self, handler: "GoldHandler") -> "GoldHandler":
        self._next = handler
        return handler

    def handle(self, context: GoldContext) -> GoldContext:
        self.process(context)
        if self._next is not None:
            return self._next.handle(context)
        return context

    @abstractmethod
    def process(self, context: GoldContext) -> None:
        ...


class GoldReadHandler(GoldHandler):
    """Load silver telemetry/incidents and the maintenance reference into pandas."""

    def process(self, context: GoldContext) -> None:
        engine = context.session.get_bind()
        batch = context.ingestion_batch_id
        where = "" if batch is None else "WHERE ingestion_batch_id = :batch"
        params = {} if batch is None else {"batch": str(batch)}

        context.telemetry = pd.read_sql(
            text(
                f"SELECT machine_id, ingestion_batch_id, timestamp, "
                f"temperature_c, pressure_bar, voltage_mean_v, rotation_rpm "
                f"FROM silver_telemetry {where}"
            ),
            engine, params=params,
        )
        context.incidents = pd.read_sql(
            text(
                f"SELECT machine, occurred_at, severity, "
                f"{', '.join(TYPE_COLS)} FROM silver_incident {where}"
            ),
            engine, params=params,
        )
        context.maintenance = pd.read_sql(
            text("SELECT machine_code, maintenance_at FROM maintenance"), engine
        )
        # maintenance_at is tz-aware; align to the naive silver timestamps.
        context.maintenance["maintenance_at"] = (
            pd.to_datetime(context.maintenance["maintenance_at"], utc=True)
            .dt.tz_localize(None)
        )
        print(
            f"[read]  telemetry={len(context.telemetry)} "
            f"incidents={len(context.incidents)} "
            f"maintenance={len(context.maintenance)}"
        )


class GoldComputeHandler(GoldHandler):
    """Compute the trailing-window features and assemble the gold rows."""

    def process(self, context: GoldContext) -> None:
        tel = context.telemetry
        if tel.empty:
            print("[compute] no telemetry, nothing to build")
            return

        buckets = {
            machine: pd.DatetimeIndex(sorted(grp["timestamp"].unique()))
            for machine, grp in tel.groupby("machine_id")
        }

        base = (
            tel[["machine_id", "timestamp", "ingestion_batch_id"]]
            .drop_duplicates(["machine_id", "timestamp"])
            .set_index(["machine_id", "timestamp"])
        )
        horizon = tel["timestamp"].max()
        features = (
            base
            .join(sensor_features(tel))
            .join(incident_features(context.incidents, buckets))
            .join(maintenance_features(context.maintenance, buckets))
            .join(label_features(context.incidents, buckets, horizon))
            .reset_index()
            .rename(columns={"machine_id": "machine_code", "timestamp": "bucket_ts"})
        )
        features["windows_end"] = features["bucket_ts"]
        features["windows_start"] = features["bucket_ts"] - pd.Timedelta(
            hours=max(WINDOWS)
        )

        # integer columns: counts and severity default to 0 when the trailing
        # window holds no incident (fully observed, so absence == 0, not null);
        # days_since_last_maintenance stays nullable.
        count_cols = (
            [f"incident_count_{w}h" for w in WINDOWS]
            + [f"type_{t}_count_{w}h" for t in TYPES for w in WINDOWS]
            + [f"severity_max_{w}h" for w in WINDOWS]
            + ["maintenance_count_30d"]
        )
        features[count_cols] = features[count_cols].fillna(0).astype(int)

        # Trim, per machine, the warmup head (incomplete trailing windows) and
        # the censored tail (forward labels reach past the observed horizon).
        span = features.groupby("machine_code")["bucket_ts"]
        head_cutoff = span.transform("min") + pd.Timedelta(hours=WARMUP_HOURS)
        tail_cutoff = span.transform("max") - pd.Timedelta(hours=max(FORWARD_WINDOWS))
        keep = (features["bucket_ts"] >= head_cutoff) & (
            features["bucket_ts"] <= tail_cutoff
        )
        dropped = int((~keep).sum())
        features = features[keep]
        print(
            f"[compute] trimmed {dropped} rows "
            f"(first {WARMUP_HOURS}h + last {max(FORWARD_WINDOWS)}h per machine)"
        )

        features = features.astype(object).where(pd.notnull(features), None)
        context.records = features.to_dict("records")
        print(f"[compute] {len(context.records)} gold rows")


class GoldPersistHandler(GoldHandler):
    """Upsert the gold rows, keyed on (machine_code, bucket_ts).

    The unique constraint spans (machine_code, bucket_ts) regardless of the
    ingestion batch, so re-running (e.g. for a fresh batch) must overwrite the
    existing snapshot for those buckets rather than insert conflicting rows.
    """

    def process(self, context: GoldContext) -> None:
        if not context.records:
            print("[save]  0 rows")
            return
        stmt = pg_insert(GoldMachineHourly)
        # on conflict, refresh every column carried in the computed rows
        # (batch id, window bounds, features, labels) but keep the conflict keys.
        update_cols = {
            name: stmt.excluded[name]
            for name in context.records[0]
            if name not in ("machine_code", "bucket_ts")
        }
        stmt = stmt.on_conflict_do_update(
            constraint="uq_gold_machine_hourly_machine_bucket",
            set_=update_cols,
        )
        context.session.execute(stmt, context.records)
        context.session.flush()
        print(f"[save]  {len(context.records)} gold rows")


class GoldSplitHandler(GoldHandler):
    """Assign each gold row to the train or test set via ``split_set``.

    The gold rows are a time series with forward-looking labels, so a random
    split would leak the future into training. Instead we split
    **chronologically** over the whole ``gold_machine_hourly`` table: the
    earliest ``train_frac`` share of the buckets become 'train', the rest
    'test'. The split is recomputed over the full table (not just the current
    batch) so a single cutoff stays consistent as new batches are appended.
    """

    def __init__(self, train_frac: float = 0.8) -> None:
        super().__init__()
        if not 0.0 < train_frac < 1.0:
            raise ValueError(f"train_frac must be in (0, 1), got {train_frac}")
        self.train_frac = train_frac

    def process(self, context: GoldContext) -> None:
        result = context.session.execute(
            text(
                """
                WITH bounds AS (
                    SELECT percentile_disc(:train_frac)
                           WITHIN GROUP (ORDER BY bucket_ts) AS cutoff
                    FROM gold_machine_hourly
                )
                UPDATE gold_machine_hourly g
                SET split_set = CASE
                    WHEN g.bucket_ts <= b.cutoff THEN 'train'
                    ELSE 'test'
                END
                FROM bounds b
                WHERE b.cutoff IS NOT NULL
                """
            ),
            {"train_frac": self.train_frac},
        )
        context.session.flush()
        print(f"[split] assigned split_set on {result.rowcount} gold rows")


class GoldImputeHandler(GoldHandler):
    """Fill remaining feature NaNs with the column mean of the **train** split.

    Runs after the split so the imputation statistics are learned on training
    rows only -- the test split never contributes to the mean, avoiding
    train/test leakage. Only sensor aggregate columns (window-edge telemetry
    gaps) can still be NaN at this point; columns with no NaN are left untouched
    by the COALESCE.
    """

    def process(self, context: GoldContext) -> None:
        cols = SENSOR_FEATURE_COLS
        means = (
            context.session.execute(
                text(
                    "SELECT "
                    + ", ".join(f"avg({c}) AS {c}" for c in cols)
                    + " FROM gold_machine_hourly WHERE split_set = 'train'"
                )
            )
            .mappings()
            .first()
        )
        if means is None:
            print("[impute] no train rows, nothing to impute")
            return
        # COALESCE each column with its train mean; NULLs get filled, the rest
        # (and any all-NULL-in-train column, whose mean is NULL) stay as-is.
        params = {c: means[c] for c in cols}
        context.session.execute(
            text(
                "UPDATE gold_machine_hourly SET "
                + ", ".join(f"{c} = COALESCE({c}, :{c})" for c in cols)
            ),
            params,
        )
        context.session.flush()
        print(f"[impute] filled feature NaNs with train-split means ({len(cols)} cols)")


def build_chain() -> GoldHandler:
    head = GoldReadHandler()
    (
        head.set_next(GoldComputeHandler())
        .set_next(GoldPersistHandler())
        .set_next(GoldSplitHandler())
        .set_next(GoldImputeHandler())
    )
    return head


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def latest_batch_id(session: Session) -> uuid.UUID | None:
    return session.scalars(
        select(IngestionBatch.ingestion_batch_id)
        .order_by(IngestionBatch.executed_at.desc())
        .limit(1)
    ).first()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the gold_machine_hourly table.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--batch", type=uuid.UUID, metavar="UUID",
                       help="ingestion_batch_id to process (default: most recent)")
    group.add_argument("--all", action="store_true",
                       help="process every batch instead of a single one")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    engine = create_engine(get_url())
    SessionLocal = sessionmaker(bind=engine)

    with SessionLocal() as session:
        if args.all:
            batch_id = None
            print("[batch] building gold for all batches")
        else:
            batch_id = args.batch or latest_batch_id(session)
            if batch_id is None:
                print("[done]  no ingestion batch found, nothing to build")
                return
            print(f"[batch] building gold for batch {batch_id}")

        context = GoldContext(session=session, ingestion_batch_id=batch_id)
        build_chain().handle(context)
        session.commit()
        target = "all batches" if args.all else f"batch {batch_id}"
        print(f"[done]  built gold for {target}")


if __name__ == "__main__":
    main()
