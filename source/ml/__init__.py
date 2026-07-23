"""Pipeline ML InduSense : prédiction d'incidents à partir du gold dataset.

Sous-modules :
- ``data``       : chargement du gold, split train/test, make_xy, valeurs manquantes
- ``models``     : modèles baseline (LR / RF / XGBoost) rééquilibrés
- ``evaluation`` : métriques, seuils, évaluation train/test, CV temporelle
- ``plots``      : graphes interactifs (matplotlib)
- ``tuning``     : recherche d'hyperparamètres (RandomizedSearchCV + Optuna)
- ``carbon``     : mesure énergie / CO₂ des entraînements (CodeCarbon)
- ``explain``    : explicabilité SHAP (TreeExplainer, summary / waterfall / dependence)
- ``tracking``   : suivi MLflow (paramètres, métriques, artefacts graphiques)

Exemple minimal ::

    from source.ml import load_train_test, evaluate_models
    from source.ml.tracking import configure_mlflow, log_comparison

    train, test = load_train_test()
    recap = evaluate_models(train, test, horizon=24, threshold=0.2)
    configure_mlflow()
    log_comparison(recap, train, horizon=24, threshold=0.2)
"""
from source.ml.data import (
    HORIZONS,
    LABEL_COLS,
    NON_FEATURE_COLS,
    get_engine,
    load_split,
    load_train_test,
    make_xy,
    missing_values,
    split_train_val,
)
from source.ml.evaluation import (
    CV_SCORING,
    baseline_reference,
    cross_validate_models,
    evaluate_models,
    fit_and_proba,
    pick_threshold,
    score_proba,
    threshold_scores,
)
from source.ml.carbon import (
    COUNTRY_ISO_CODE,
    emissions_table,
    measure,
    read_emissions,
    track_emissions,
)
from source.ml.explain import (
    plot_bar,
    plot_dependence,
    plot_summary,
    plot_waterfall,
    top_features,
    tree_explainer,
)
from source.ml.models import build_models
from source.ml.tuning import (
    build_optuna_models,
    run_optuna,
    tune_model,
)

__all__ = [
    "HORIZONS", "LABEL_COLS", "NON_FEATURE_COLS",
    "get_engine", "load_split", "load_train_test", "make_xy", "missing_values",
    "split_train_val",
    "build_models",
    "CV_SCORING", "score_proba", "threshold_scores", "pick_threshold",
    "evaluate_models", "baseline_reference", "fit_and_proba", "cross_validate_models",
    "tune_model", "run_optuna", "build_optuna_models",
    "COUNTRY_ISO_CODE", "track_emissions", "measure", "emissions_table", "read_emissions",
    "tree_explainer", "top_features",
    "plot_summary", "plot_bar", "plot_waterfall", "plot_dependence",
]
