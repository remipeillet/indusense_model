"""Modèles baseline pour la prédiction d'incidents (classe positive rare)."""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from source import config


def build_models(y_train: pd.Series) -> dict:
    """Les trois modèles, rééquilibrés pour la classe positive (incidents rares).

    - Régression logistique : features standardisées (`StandardScaler`) + poids
      de classe équilibrés.
    - Random Forest : `class_weight="balanced"`.
    - XGBoost : `scale_pos_weight = neg / pos`.
    """
    pos = int(y_train.sum())
    neg = len(y_train) - pos
    scale_pos_weight = neg / pos if pos else 1.0
    return {
        "Régression logistique": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            n_jobs=-1,
            class_weight="balanced",
            random_state=config.RANDOM_SEED,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=10,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1,
            random_state=config.RANDOM_SEED,
        ),
    }
