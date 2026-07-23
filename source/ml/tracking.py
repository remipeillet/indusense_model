"""Suivi d'expériences MLflow : paramètres, métriques et artefacts graphiques.

Backend SQLite (``sqlite:///mlflow.db``) ; on utilise ``mlflow-skinny`` (pas d'UI web
embarquée — lancer l'UI depuis un environnement dédié, cf. ``mlflow_ui.sh``).

Chaque run peut embarquer jusqu'à 9 figures : matrice de confusion, courbe PR,
calibration, importance des features, balayage de seuil, distribution des scores,
SHAP summary, et (pour Optuna) historique + importance des hyperparamètres.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    precision_recall_curve,
)

from source import config
from source.ml.data import make_xy
from source.ml.evaluation import score_proba, threshold_scores
from source.ml.models import build_models

DEFAULT_URI = config.MLFLOW_URI
DEFAULT_EXPERIMENT = "indusense-incident-prediction"


def configure_mlflow(uri: str = DEFAULT_URI, experiment: str = DEFAULT_EXPERIMENT):
    """Configure le backend de tracking et l'expérience courante."""
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)


def _loggable_params(model) -> dict:
    """Hyperparamètres scalaires de l'estimateur (loggables tels quels)."""
    return {
        k: v
        for k, v in model.get_params(deep=True).items()
        if isinstance(v, (int, float, str, bool)) or v is None
    }


# --------------------------------------------------------------------------- #
# Figures (artefacts du run MLflow courant)
# --------------------------------------------------------------------------- #
def log_confusion_figure(tn, fp, fn, tp, title: str):
    cm = np.array([[int(tn), int(fp)], [int(fn), int(tp)]])
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay(cm, display_labels=["normal", "incident"]).plot(
        cmap="Blues", colorbar=False, ax=ax
    )
    ax.set_title(title)
    plt.tight_layout()
    mlflow.log_figure(fig, "confusion_matrix.png")
    plt.close(fig)


def log_pr_curve(y_true, proba, title: str):
    prec, rec, _ = precision_recall_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rec, prec, label=f"AP={average_precision_score(y_true, proba):.3f}")
    ax.axhline(float(np.mean(y_true)), color="k", ls="--", lw=1, label="aléatoire")
    ax.set(xlabel="Recall", ylabel="Precision", title=f"PR — {title}")
    ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
    mlflow.log_figure(fig, "precision_recall_curve.png")
    plt.close(fig)


def log_calibration_curve(y_true, proba, title: str):
    frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="parfaitement calibré")
    ax.plot(mean_pred, frac_pos, "o-", label="modèle")
    ax.set(xlabel="proba prédite moyenne", ylabel="fréquence réelle d'incidents",
           title=f"Calibration — {title}")
    ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
    mlflow.log_figure(fig, "calibration_curve.png")
    plt.close(fig)


def log_feature_importance(model, feature_names, title: str, top: int = 20):
    """Importance des features : importances (RF/XGB) ou |coef| (LR)."""
    est = list(model.named_steps.values())[-1] if hasattr(model, "named_steps") else model
    if hasattr(est, "feature_importances_"):
        imp, label = est.feature_importances_, "importance"
    elif hasattr(est, "coef_"):
        imp, label = np.abs(est.coef_).ravel(), "|coef|"
    else:
        return
    s = pd.Series(imp, index=feature_names).sort_values(ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(7, max(3, 0.3 * len(s))))
    s.iloc[::-1].plot(kind="barh", ax=ax, color="steelblue")
    ax.set(title=f"Top {top} features — {title}", xlabel=label)
    plt.tight_layout()
    mlflow.log_figure(fig, "feature_importance.png")
    plt.close(fig)


def log_threshold_sweep(y_true, proba, title: str):
    sw = threshold_scores(y_true, proba)
    fig, ax = plt.subplots(figsize=(6, 4))
    for col in ("precision", "recall", "f1"):
        ax.plot(sw["threshold"], sw[col], label=col)
    best = sw.loc[sw["f1"].idxmax()]
    ax.axvline(best["threshold"], color="grey", ls="--", lw=1,
               label=f"F1 max @ {best['threshold']:.2f}")
    ax.set(xlabel="seuil", ylabel="score", title=f"Seuil — {title}")
    ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
    mlflow.log_figure(fig, "threshold_sweep.png")
    plt.close(fig)


def log_score_distribution(y_true, proba, title: str):
    y_arr = np.asarray(y_true)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(proba[y_arr == 0], bins=50, alpha=0.6, density=True, label="normal")
    ax.hist(proba[y_arr == 1], bins=50, alpha=0.6, density=True, label="incident")
    ax.set(xlabel="proba prédite d'incident", ylabel="densité",
           title=f"Distribution des scores — {title}")
    ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
    mlflow.log_figure(fig, "score_distribution.png")
    plt.close(fig)


def log_shap_summary(model, X_test, feats, title: str, sample: int = 200):
    """SHAP summary (modèles à base d'arbres RF/XGB ; LR : voir |coef|).

    ⚠️ Le coût SHAP explose avec la profondeur des arbres (RF ``max_depth=None``
    = très lent). ``sample`` limité à 200 lignes ; augmenter en connaissance de cause.
    """
    est = list(model.named_steps.values())[-1] if hasattr(model, "named_steps") else model
    if not hasattr(est, "feature_importances_"):
        return
    import shap

    Xs = X_test.sample(min(sample, len(X_test)), random_state=42)
    sv = shap.TreeExplainer(est).shap_values(Xs)
    vals = sv[1] if isinstance(sv, list) and len(sv) == 2 else sv
    if getattr(vals, "ndim", 2) == 3:  # (n, features, classes) -> classe positive
        vals = vals[:, :, 1]
    plt.figure()
    shap.summary_plot(vals, Xs, feature_names=feats, show=False, max_display=15)
    plt.tight_layout()
    mlflow.log_figure(plt.gcf(), "shap_summary.png")
    plt.close("all")


def log_optuna_figures(study):
    """Historique d'optimisation + importance des hyperparamètres Optuna."""
    from optuna.visualization.matplotlib import (
        plot_optimization_history,
        plot_param_importances,
    )
    ax = plot_optimization_history(study)
    mlflow.log_figure(ax.figure, "optuna_history.png")
    plt.close("all")
    ax = plot_param_importances(study)
    mlflow.log_figure(ax.figure, "optuna_param_importances.png")
    plt.close("all")


def log_model_figures(model, X_test, y_test, feats, title: str):
    """PR + calibration + importance + seuil + distribution + SHAP (arbres)."""
    proba = model.predict_proba(X_test)[:, 1]
    log_pr_curve(y_test, proba, title)
    log_calibration_curve(y_test, proba, title)
    log_feature_importance(model, feats, title)
    log_threshold_sweep(y_test, proba, title)
    log_score_distribution(y_test, proba, title)
    log_shap_summary(model, X_test, feats, title)


# --------------------------------------------------------------------------- #
# Runs complets
# --------------------------------------------------------------------------- #
def log_fitted_model(name, model, X_train, y_train, X_test, y_test, feats,
                     stage, horizon, threshold=0.2, extra_params=None, study=None):
    """Entraîne un modèle et logge un run complet : params + métriques + toutes les
    figures (confusion + PR + calibration + importance + seuil + scores + SHAP).
    Si `study` est fourni, ajoute les figures Optuna. Renvoie les métriques."""
    model.fit(X_train, y_train)
    met = score_proba(name, y_test, model.predict_proba(X_test)[:, 1], threshold)
    with mlflow.start_run(run_name=f"{name} (h{horizon})"):
        mlflow.set_tag("model", name)
        mlflow.set_tag("stage", stage)
        mlflow.log_params(_loggable_params(model))
        if extra_params:
            mlflow.log_params({k: str(v) for k, v in extra_params.items()})
        mlflow.log_params({"model": name, "horizon": horizon,
                           "threshold": threshold, "n_features": len(feats)})
        if study is not None:
            mlflow.log_metric("pr_auc_cv_best", study.best_value)
        mlflow.log_metrics({k: float(v) for k, v in met.items() if k != "modèle"})
        log_confusion_figure(met["tn"], met["fp"], met["fn"], met["tp"], f"{name} (h{horizon})")
        log_model_figures(model, X_test, y_test, feats, f"{name} (h{horizon})")
        if study is not None:
            log_optuna_figures(study)
    return met


def log_comparison(
    recap: pd.DataFrame,
    train: pd.DataFrame,
    horizon: int,
    threshold: float,
    extra_params: dict[str, dict] | None = None,
):
    """Logge un run par ligne du récap (params + métriques + matrice de confusion).

    Réutilise un récap déjà calculé (aucun réentraînement, donc pas des autres graphes
    qui nécessitent le modèle : voir ``log_fitted_model``). `train` sert à retrouver
    les hyperparamètres des modèles de base et le nb de features.
    """
    extra_params = extra_params or {}
    _, y_train, feats = make_xy(train, horizon)
    template = build_models(y_train)  # non entraînés, juste pour les hyperparamètres
    for name, row in recap.iterrows():
        with mlflow.start_run(run_name=f"{name} (h{horizon})"):
            mlflow.set_tag("model", name)
            if name in template:
                mlflow.log_params(_loggable_params(template[name]))
            if name in extra_params:
                mlflow.log_params({k: str(v) for k, v in extra_params[name].items()})
            mlflow.log_params({"model": name, "horizon": horizon,
                               "threshold": threshold, "n_features": len(feats)})
            mlflow.log_metrics({k: float(v) for k, v in row.items()})
            if {"tn", "fp", "fn", "tp"} <= set(row.index):
                log_confusion_figure(row["tn"], row["fp"], row["fn"], row["tp"],
                                     f"{name} (h{horizon})")
    print(f"{len(recap)} runs loggés dans l'expérience courante.")


def log_cv(cv_results: pd.DataFrame, train: pd.DataFrame, horizon: int, n_splits: int,
           scoring=("average_precision", "roc_auc", "f1", "recall", "precision")):
    """Logge la CV temporelle : un run par modèle, métriques `<m>_cv_mean/_cv_std`."""
    _, y_train, feats = make_xy(train, horizon)
    template = build_models(y_train)
    for name, row in cv_results.iterrows():
        with mlflow.start_run(run_name=f"{name} CV (h{horizon})"):
            mlflow.set_tag("model", name)
            mlflow.set_tag("stage", "cv")
            if name in template:
                mlflow.log_params(_loggable_params(template[name]))
            mlflow.log_params({"model": name, "horizon": horizon,
                               "cv": f"TimeSeriesSplit({n_splits})", "n_features": len(feats)})
            metrics = {}
            for s in scoring:
                metrics[f"{s}_cv_mean"] = float(row[f"{s}_mean"])
                metrics[f"{s}_cv_std"] = float(row[f"{s}_std"])
            mlflow.log_metrics(metrics)
    print(f"{len(cv_results)} runs CV loggés (stage=cv).")
