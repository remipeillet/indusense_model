"""Chargement du gold dataset et préparation features / cible.

Les fonctions ne dépendent d'aucune variable globale : l'``engine`` SQLAlchemy et
les DataFrames sont passés explicitement.
"""
from __future__ import annotations

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from source.orchestrator import get_url

HORIZONS = (6, 12, 24, 48)
LABEL_COLS = [f"label_incident_next_{h}h" for h in HORIZONS]
# Colonnes non-features : identifiants, horodatage, bookkeeping, cibles.
NON_FEATURE_COLS = [
    "gold_machine_hourly_id",
    "ingestion_batch_id",
    "machine_code",
    "bucket_ts",
    "windows_start",
    "windows_end",
    "created_at",
    "split_set",
    *LABEL_COLS,
]


def get_engine() -> Engine:
    """Engine SQLAlchemy vers la base InduSense (identifiants lus depuis .env)."""
    return create_engine(get_url())


def load_split(split: str, engine: Engine | None = None) -> pd.DataFrame:
    """Charge les lignes gold d'un set ('train' ou 'test'), triées chronologiquement."""
    engine = engine or get_engine()
    return pd.read_sql(
        "SELECT * FROM gold_machine_hourly "
        "WHERE split_set = %(split)s "
        "ORDER BY bucket_ts, machine_code",
        engine,
        params={"split": split},
    )


def load_train_test(engine: Engine | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Charge (train, test) en une fois."""
    engine = engine or get_engine()
    return load_split("train", engine), load_split("test", engine)


def split_train_val(
    train: pd.DataFrame, val_frac: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Découpe un `val` **chronologique** dans la queue du `train`.

    Le split base train/test ne comporte que deux ensembles ; pour tuner sans
    toucher au `test` (qui reste intouché jusqu'à l'évaluation finale), on isole
    une validation en fin de `train`. Les `val_frac` derniers *buckets* (par
    `bucket_ts`) deviennent `val`, le reste (le plus ancien) reste `train`.

    Le découpage se fait sur les `bucket_ts` **uniques** : toutes les machines
    d'un même horodatage tombent du même côté (train_inner < val, aucune fuite).
    """
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")
    buckets = pd.Series(train["bucket_ts"].unique()).sort_values()
    cutoff = buckets.iloc[int(len(buckets) * (1 - val_frac))]
    inner = train[train["bucket_ts"] < cutoff]
    val = train[train["bucket_ts"] >= cutoff]
    return inner, val


def make_xy(
    df: pd.DataFrame, horizon: int = 24, feature_cols: list[str] | None = None
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Construit (X, y, feature_cols) pour un horizon donné.

    Les features sont toutes les colonnes numériques hors identifiants/cibles.
    Passer `feature_cols` (dérivé du train) au test garantit les mêmes colonnes,
    dans le même ordre. Les lignes au label censuré (NaN) sont exclues.
    """
    label = f"label_incident_next_{horizon}h"
    data = df.dropna(subset=[label])
    if feature_cols is None:
        feature_cols = [
            c
            for c in df.columns
            if c not in NON_FEATURE_COLS and pd.api.types.is_numeric_dtype(df[c])
        ]
    X = data[feature_cols].astype(float)
    y = data[label].astype(int)
    return X, y, feature_cols


def missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Colonnes avec valeurs manquantes : compte + pourcentage, tri décroissant."""
    n = df.isna().sum()
    n = n[n > 0].sort_values(ascending=False)
    return pd.DataFrame({"n_missing": n, "pct_missing": (n / len(df) * 100).round(2)})
