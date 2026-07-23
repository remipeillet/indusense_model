"""Graphes interactifs (affichage via matplotlib) pour l'analyse des modèles.

Ces fonctions appellent ``plt.show()`` — pour logger les mêmes graphes en artefacts
MLflow, voir ``source.ml.tracking``.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from source.ml.evaluation import threshold_scores


def plot_comparison(recap: pd.DataFrame, metrics=("recall", "f1", "roc_auc", "pr_auc")):
    """Bar chart groupé comparant les modèles sur les métriques discriminantes."""
    ax = recap[list(metrics)].plot(kind="bar", figsize=(11, 5), rot=0)
    ax.set_title("Comparaison des modèles")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1)
    ax.legend(title="métrique", bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_confusion_from_recap(recap: pd.DataFrame):
    """Matrices de confusion à partir des colonnes tn/fp/fn/tp du récap."""
    fig, axes = plt.subplots(1, len(recap), figsize=(4.5 * len(recap), 4))
    if len(recap) == 1:
        axes = [axes]
    for ax, (name, row) in zip(axes, recap.iterrows()):
        cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=int)
        ConfusionMatrixDisplay(cm, display_labels=["normal", "incident"]).plot(
            cmap="Blues", colorbar=False, ax=ax
        )
        ax.set_title(name)
    plt.tight_layout()
    plt.show()


def plot_threshold_sweep(probas: dict, y_test):
    """Un sous-graphe par modèle : precision/recall/f1 vs seuil, seuil F1-max marqué."""
    fig, axes = plt.subplots(1, len(probas), figsize=(5 * len(probas), 4), sharey=True)
    if len(probas) == 1:
        axes = [axes]
    for ax, (name, proba) in zip(axes, probas.items()):
        sw = threshold_scores(y_test, proba)
        for col in ("precision", "recall", "f1"):
            ax.plot(sw["threshold"], sw[col], label=col)
        best = sw.loc[sw["f1"].idxmax()]
        ax.axvline(best["threshold"], color="grey", ls="--", lw=1)
        ax.set_title(f"{name}\nF1 max={best['f1']:.3f} @ seuil={best['threshold']:.2f}")
        ax.set_xlabel("seuil")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("score")
    axes[0].legend()
    plt.tight_layout()
    plt.show()


def plot_confusion_matrices(probas: dict, y_test, threshold: float = 0.5):
    """Une matrice de confusion (heatmap) par modèle, au seuil donné."""
    fig, axes = plt.subplots(1, len(probas), figsize=(4.5 * len(probas), 4))
    if len(probas) == 1:
        axes = [axes]
    for ax, (name, proba) in zip(axes, probas.items()):
        pred = (proba >= threshold).astype(int)
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, labels=[0, 1], display_labels=["normal", "incident"],
            cmap="Blues", colorbar=False, ax=ax,
        )
        ax.set_title(f"{name}\n(seuil={threshold})")
    plt.tight_layout()
    plt.show()


def plot_roc_pr_curves(probas: dict, y_test):
    """Courbes ROC et Precision-Recall superposées pour tous les modèles."""
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5))
    base_rate = float(np.mean(y_test))
    for name, proba in probas.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, proba):.3f})")
        prec, rec, _ = precision_recall_curve(y_test, proba)
        ax_pr.plot(rec, prec, label=f"{name} (AP={average_precision_score(y_test, proba):.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, label="aléatoire")
    ax_roc.set(xlabel="FPR (taux de fausses alertes)", ylabel="TPR (recall)", title="Courbe ROC")
    ax_pr.axhline(base_rate, color="k", ls="--", lw=1, label=f"aléatoire ({base_rate:.2f})")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Courbe Precision-Recall")
    for ax in (ax_roc, ax_pr):
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_optuna_history(study, title: str | None = None):
    """Historique d'optimisation : PR-AUC CV par essai + meilleur score courant."""
    from optuna.visualization.matplotlib import plot_optimization_history

    ax = plot_optimization_history(study)
    ax.set_title(title or f"Historique d'optimisation — {study.study_name}")
    ax.figure.set_size_inches(9, 5)
    plt.tight_layout()
    plt.show()


def plot_optuna_importances(study, title: str | None = None):
    """Importance des hyperparamètres (variance de l'objectif expliquée)."""
    from optuna.visualization.matplotlib import plot_param_importances

    ax = plot_param_importances(study)
    ax.set_title(title or f"Importance des hyperparamètres — {study.study_name}")
    ax.figure.set_size_inches(9, 5)
    plt.tight_layout()
    plt.show()


def plot_optuna_slice(study, params: list[str] | None = None):
    """Slice plot : PR-AUC en fonction de chaque HP (lecture de la stabilité).

    `params` (ex. les 2-3 HP dominants issus de l'importance) restreint l'affichage.
    """
    from optuna.visualization.matplotlib import plot_slice

    plot_slice(study, params=params)
    plt.gcf().set_size_inches(4.5 * (len(params) if params else 3), 4)
    plt.show()


def plot_perf_vs_co2(
    table: pd.DataFrame, perf_col: str = "perf", co2_col: str = "gCO2eq"
):
    """Nuage **performance vs CO₂** : positionne baseline / frugal / lourd.

    `table` : index = nom de la stratégie, colonnes perf (ex. PR-AUC) et gCO2eq
    (typiquement le tableau de :func:`source.ml.carbon.emissions_table`). Idéal =
    haut-gauche (perf élevée, CO₂ faible).
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(table[co2_col], table[perf_col], s=90, color="steelblue", zorder=3)
    for name, row in table.iterrows():
        ax.annotate(
            str(name), (row[co2_col], row[perf_col]),
            textcoords="offset points", xytext=(8, 4), fontsize=9,
        )
    ax.set(xlabel="CO₂ (gCO2eq)", ylabel=perf_col, title="Performance vs empreinte CO₂")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_cv(cv_df: pd.DataFrame, metric: str = "average_precision"):
    """Bar chart moyenne ± écart-type d'une métrique CV, par modèle."""
    ax = cv_df[f"{metric}_mean"].plot(
        kind="bar", yerr=cv_df[f"{metric}_std"], figsize=(8, 5), rot=0,
        capsize=5, color="steelblue",
    )
    ax.set_title(f"CV temporelle — {metric} (moyenne ± écart-type sur les folds)")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()
