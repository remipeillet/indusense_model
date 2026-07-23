"""Recherche d'hyperparamètres, optimisée sur le PR-AUC en CV temporelle.

Deux approches :
- ``tune_model`` : ``RandomizedSearchCV`` avec ``TimeSeriesSplit``.
- ``run_optuna`` : Optuna (TPE) avec persistance SQLite (études reprenables).

Aucune fuite : la CV est temporelle et le `test` ne sert qu'à l'évaluation finale.
"""
from __future__ import annotations

import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    TimeSeriesSplit,
    cross_val_score,
)
from xgboost import XGBClassifier

from source import config
from source.ml.data import make_xy


# --------------------------------------------------------------------------- #
# RandomizedSearchCV
# --------------------------------------------------------------------------- #
def tune_model(estimator, param_dist, train, horizon=24, n_iter=10, n_splits=3):
    """RandomizedSearchCV (scoring=PR-AUC) avec TimeSeriesSplit sur le `train`.

    `train` doit être trié chronologiquement (garanti par load_split). n_jobs=1 au
    niveau de la recherche : les estimateurs parallélisent déjà en interne.
    """
    X_train, y_train, _ = make_xy(train, horizon)
    search = RandomizedSearchCV(
        estimator,
        param_dist,
        n_iter=n_iter,
        scoring="average_precision",
        cv=TimeSeriesSplit(n_splits=n_splits),
        n_jobs=1,
        random_state=config.RANDOM_SEED,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search


# --------------------------------------------------------------------------- #
# Optuna
# --------------------------------------------------------------------------- #
def _cv_pr_auc(model, X, y, n_splits: int) -> float:
    """PR-AUC moyen en CV temporelle — le score qu'Optuna maximise."""
    return cross_val_score(
        model, X, y,
        cv=TimeSeriesSplit(n_splits=n_splits),
        scoring="average_precision",
        n_jobs=1,
    ).mean()


def rf_objective(trial, X, y, n_splits):
    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 100, 400, step=100),
        max_depth=trial.suggest_categorical("max_depth", [10, 20, 30, None]),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 50, log=True),
        max_features=trial.suggest_categorical("max_features", ["sqrt", 0.3, 0.5]),
        class_weight=trial.suggest_categorical(
            "class_weight", ["balanced", "balanced_subsample"]
        ),
    )
    return _cv_pr_auc(RandomForestClassifier(**params, n_jobs=-1, random_state=config.RANDOM_SEED), X, y, n_splits)


def xgb_objective(trial, X, y, n_splits, spw, early_stopping_rounds: int = 30):
    """Objectif XGBoost : PR-AUC moyen en CV temporelle, avec **pruning**.

    Espace de recherche borné et plausible aligné sur la consigne B7 :
    ``n_estimators, max_depth, learning_rate, subsample, colsample_bytree,
    min_child_weight, reg_lambda, reg_alpha, scale_pos_weight``.

    Deux niveaux de pruning :
    - **itérations XGBoost** : ``early_stopping_rounds`` sur la PR-AUC de validation
      du fold → on arrête d'ajouter des arbres dès que le gain plafonne ;
    - **essai Optuna** : on ``report`` la PR-AUC CV courante fold après fold et on
      coupe l'essai (``should_prune``) s'il est en-dessous de la médiane des autres.
    """
    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 200, 800, step=100),
        max_depth=trial.suggest_int("max_depth", 3, 10),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        scale_pos_weight=trial.suggest_float("scale_pos_weight", spw * 0.5, spw * 3.0),
    )
    X_arr, y_arr = np.asarray(X), np.asarray(y)
    scores: list[float] = []
    for step, (tr, va) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(X_arr)):
        model = XGBClassifier(
            **params,
            eval_metric="aucpr",
            early_stopping_rounds=early_stopping_rounds,
            n_jobs=-1,
            random_state=config.RANDOM_SEED,
        )
        model.fit(X_arr[tr], y_arr[tr], eval_set=[(X_arr[va], y_arr[va])], verbose=False)
        proba = model.predict_proba(X_arr[va])[:, 1]
        scores.append(average_precision_score(y_arr[va], proba))
        trial.report(float(np.mean(scores)), step)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return float(np.mean(scores))


def run_optuna(
    train: pd.DataFrame,
    horizon: int = 24,
    n_trials_rf: int = 15,
    n_trials_xgb: int = 30,
    n_splits: int = 3,
    storage: str | None = None,
    timeout: float | None = None,
    callbacks: list | None = None,
) -> dict:
    """Lance les études RF et XGBoost avec persistance SQLite (reprenables).

    Étude **bornée** : sampler TPE (``seed`` fixé, reproductible), ``MedianPruner``
    et double budget ``n_trials`` **et** ``timeout`` (secondes, coupe l'étude quel
    que soit le nombre d'essais atteint). Seul l'objectif XGBoost exploite le
    pruning (report inter-folds) ; RF est laissé complet.

    Renvoie ``{"Random Forest": study_rf, "XGBoost": study_xgb}``. Les meilleurs
    modèles se reconstruisent via ``study.best_params`` (voir ``build_optuna_models``).
    ⚠️ Ré-appeler AJOUTE `n_trials` essais à l'étude existante (supprimer optuna.db
    ou changer les study_name pour repartir de zéro).
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = storage or config.OPTUNA_STORAGE
    X_tr, y_tr, _ = make_xy(train, horizon)
    spw = (len(y_tr) - y_tr.sum()) / y_tr.sum()
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)

    studies = {}
    rf = optuna.create_study(
        direction="maximize", study_name=f"rf_h{horizon}",
        storage=storage, load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=config.RANDOM_SEED),
    )
    rf.optimize(lambda t: rf_objective(t, X_tr, y_tr, n_splits),
                n_trials=n_trials_rf, timeout=timeout, callbacks=callbacks)
    studies["Random Forest"] = rf

    xgb = optuna.create_study(
        direction="maximize", study_name=f"xgb_h{horizon}",
        storage=storage, load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=config.RANDOM_SEED),
        pruner=pruner,
    )
    xgb.optimize(lambda t: xgb_objective(t, X_tr, y_tr, n_splits, spw),
                 n_trials=n_trials_xgb, timeout=timeout, callbacks=callbacks)
    studies["XGBoost"] = xgb
    return studies


def build_optuna_models(studies: dict) -> dict:
    """Reconstruit les modèles à partir des meilleurs hyperparamètres des études."""
    return {
        "Random Forest (optuna)": RandomForestClassifier(
            **studies["Random Forest"].best_params, n_jobs=-1, random_state=config.RANDOM_SEED
        ),
        "XGBoost (optuna)": XGBClassifier(
            **studies["XGBoost"].best_params, eval_metric="logloss",
            n_jobs=-1, random_state=config.RANDOM_SEED,
        ),
    }
