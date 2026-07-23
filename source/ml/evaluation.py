"""Métriques, sélection de seuil, évaluation train/test et CV temporelle.

Toutes les évaluations respectent la nature série temporelle : le split train/test
est chronologique et la CV utilise ``TimeSeriesSplit`` (jamais de fuite du futur).
"""
from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from source.ml.data import make_xy
from source.ml.models import build_models

CV_SCORING = ("average_precision", "roc_auc", "f1", "recall", "precision")


def score_proba(name: str, y_true, proba, threshold: float = 0.5) -> dict:
    """Ligne de métriques (dont la matrice de confusion) à partir des probabilités."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "modèle": name,
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def threshold_scores(y_true, proba) -> pd.DataFrame:
    """precision / recall / f1 en fonction du seuil (via precision_recall_curve)."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    prec, rec = prec[:-1], rec[:-1]  # le dernier point n'a pas de seuil associé
    return pd.DataFrame(
        {
            "threshold": thr,
            "precision": prec,
            "recall": rec,
            "f1": 2 * prec * rec / (prec + rec + 1e-12),
        }
    )


def pick_threshold(y_true, proba, cost_fn_over_fp: float = 5.0) -> pd.DataFrame:
    """Seuils optimaux : max F1 et min coût (k·FN + FP).

    `cost_fn_over_fp` (k) = coût d'un incident raté (FN) relatif à une fausse alerte
    (FP). Métriques finales recalculées exactement via confusion_matrix au seuil retenu.
    """
    prec, rec, thr = precision_recall_curve(y_true, proba)
    prec, rec = prec[:-1], rec[:-1]
    P = int(np.sum(y_true))
    tp = rec * P
    fn = P - tp
    fp = tp * (1 - prec) / np.clip(prec, 1e-9, None)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    cost = cost_fn_over_fp * fn + fp
    chosen = {
        "max F1": float(thr[int(np.argmax(f1))]),
        f"min coût (FN={cost_fn_over_fp:g}×FP)": float(thr[int(np.argmin(cost))]),
    }
    rows = []
    for label, t in chosen.items():
        pred = (proba >= t).astype(int)
        tn, fp_, fn_, tp_ = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "critère": label,
                "seuil": round(t, 3),
                "recall": round(recall_score(y_true, pred, zero_division=0), 3),
                "precision": round(precision_score(y_true, pred, zero_division=0), 3),
                "f1": round(f1_score(y_true, pred, zero_division=0), 3),
                "TP": int(tp_), "FP": int(fp_), "FN": int(fn_), "TN": int(tn),
            }
        )
    return pd.DataFrame(rows).set_index("critère")


def evaluate_models(
    train: pd.DataFrame, test: pd.DataFrame, horizon: int = 24, threshold: float = 0.5
) -> pd.DataFrame:
    """Entraîne les 3 modèles sur `train`, évalue sur `test`, renvoie le récap.

    Une ligne par modèle : accuracy / precision / recall / f1 / roc_auc / pr_auc,
    matrice de confusion (tn/fp/fn/tp) et temps d'entraînement (s).
    """
    X_train, y_train, feats = make_xy(train, horizon)
    X_test, y_test, _ = make_xy(test, horizon, feats)
    rows = []
    for name, model in build_models(y_train).items():
        t0 = perf_counter()
        model.fit(X_train, y_train)
        fit_s = perf_counter() - t0
        proba = model.predict_proba(X_test)[:, 1]
        row = score_proba(name, y_test, proba, threshold)
        row["fit_s"] = round(fit_s, 2)
        rows.append(row)
    return pd.DataFrame(rows).set_index("modèle").round(4)


def baseline_reference(
    train_inner: pd.DataFrame, val: pd.DataFrame, horizon: int = 24
) -> pd.DataFrame:
    """Tableau de référence **figé avant tuning** : baselines évaluées sur `val`.

    On entraîne les modèles de base sur `train_inner` et on mesure `PR-AUC` et
    `AUC` sur la validation. C'est le score que l'étude Optuna cherchera à battre
    — figé *avant* de tuner pour éviter d'ajuster le critère de succès après coup
    (biais de confirmation). Le `test` n'intervient jamais ici.
    """
    recap = evaluate_models(train_inner, val, horizon)
    return recap[["pr_auc", "roc_auc"]].rename(
        columns={"pr_auc": "PR-AUC (val)", "roc_auc": "AUC (val)"}
    )


def fit_and_proba(
    train: pd.DataFrame, test: pd.DataFrame, horizon: int = 24
) -> tuple[dict, pd.Series]:
    """Entraîne les 3 modèles de base, renvoie {nom: proba_test} et y_test."""
    X_train, y_train, feats = make_xy(train, horizon)
    X_test, y_test, _ = make_xy(test, horizon, feats)
    probas = {}
    for name, model in build_models(y_train).items():
        model.fit(X_train, y_train)
        probas[name] = model.predict_proba(X_test)[:, 1]
    return probas, y_test


def cross_validate_models(
    train: pd.DataFrame,
    horizon: int = 24,
    n_splits: int = 5,
    scoring: tuple[str, ...] = CV_SCORING,
) -> pd.DataFrame:
    """Validation croisée temporelle (TimeSeriesSplit) des 3 modèles sur le `train`.

    Renvoie moyenne et écart-type de chaque métrique sur les folds + temps moyen.
    ⏱️ Coûteux (chaque modèle est réentraîné `n_splits` fois).
    """
    X, y, _ = make_xy(train, horizon)
    cv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    for name, model in build_models(y).items():
        res = cross_validate(model, X, y, cv=cv, scoring=list(scoring), n_jobs=1)
        row = {"modèle": name}
        for s in scoring:
            row[f"{s}_mean"] = res[f"test_{s}"].mean()
            row[f"{s}_std"] = res[f"test_{s}"].std()
        row["fit_s_mean"] = res["fit_time"].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("modèle").round(4)
