"""Explicabilité du modèle d'arbres retenu avec SHAP.

``TreeExplainer`` est exact et rapide sur les modèles à base d'arbres (XGBoost,
Random Forest). Les valeurs SHAP décomposent chaque prédiction en contributions
additives par feature : signe = direction (pousse vers / contre la panne),
amplitude = poids. On distingue **importance** (|SHAP| moyen, corrélation avec la
sortie) de **causalité** (que SHAP ne démontre pas).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def tree_explainer(model, X: pd.DataFrame):
    """Construit un ``TreeExplainer`` et calcule les valeurs SHAP sur ``X``.

    Le modèle doit être **déjà entraîné**. ``X`` est typiquement un échantillon de
    validation (pas le test). Renvoie ``(explainer, shap_values)`` où
    ``shap_values`` est une ``shap.Explanation`` (``.values`` / ``.data`` /
    ``.feature_names``).
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)
    # Sorties binaires à base d'arbres (ex. RandomForest) : SHAP renvoie parfois
    # un tenseur (n, features, classes) → on garde la classe positive (panne).
    if getattr(shap_values.values, "ndim", 2) == 3:
        shap_values = shap_values[..., 1]
    return explainer, shap_values


def top_features(shap_values, n: int = 10) -> pd.DataFrame:
    """Top-``n`` features par ``|SHAP|`` moyen + effet moyen signé (direction).

    ``mean_abs_shap`` : force de l'impact (importance globale).
    ``mean_shap`` : effet moyen signé — positif = pousse en moyenne vers la panne.
    """
    vals = np.asarray(shap_values.values)
    names = list(shap_values.feature_names)
    out = pd.DataFrame(
        {
            "mean_abs_shap": np.abs(vals).mean(axis=0),
            "mean_shap": vals.mean(axis=0),
        },
        index=names,
    )
    return out.sort_values("mean_abs_shap", ascending=False).head(n).round(4)


def plot_summary(shap_values, max_display: int = 15):
    """Summary plot (beeswarm) : distribution des SHAP par feature."""
    shap.plots.beeswarm(shap_values, max_display=max_display, show=False)
    plt.tight_layout()
    plt.show()


def plot_bar(shap_values, max_display: int = 15):
    """Importance en barres : moyenne des |SHAP| par feature."""
    shap.plots.bar(shap_values, max_display=max_display, show=False)
    plt.tight_layout()
    plt.show()


def plot_waterfall(shap_values, index: int = 0, max_display: int = 12):
    """Waterfall d'**une** prédiction : contributions feature par feature.

    ``index`` = position de la ligne dans l'échantillon expliqué (ex. un
    ``machine × heure`` flagué).
    """
    shap.plots.waterfall(shap_values[index], max_display=max_display, show=False)
    plt.tight_layout()
    plt.show()


def plot_dependence(shap_values, feature: str, color: str | None = None):
    """Dependence plot : SHAP d'une feature en fonction de sa valeur.

    ``color`` (nom d'une autre feature) colore par interaction ; ``None`` laisse
    SHAP choisir la feature d'interaction la plus forte.
    """
    col = shap_values[:, feature]
    shap.plots.scatter(col, color=shap_values if color is None else shap_values[:, color], show=False)
    plt.tight_layout()
    plt.show()
