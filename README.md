# InduSense — B7 : Optimisation, éco-conception & explicabilité *(maintenance ML)*

Livrable du module B7, **volet Machine Learning** (prédiction d'incidents). Le
projet applique la **règle des trois couches** :

- **`02_optimisation_explicabilite.ipynb`** — couche *raconter* : importe la logique,
  orchestre, produit figures + commentaires (Parties A→C + synthèse E).
- **`source/`** — couche *logique* testable : fonctions pures, aucun chemin en dur.
- **`scripts/`** — couche *pipeline* : rejoue tout de bout en bout en une commande.

## Arborescence

```
source/
  config.py              chemins (racine), RANDOM_SEED, COUNTRY_ISO_CODE, URIs MLflow/Optuna
  ml/                    maintenance ML
    data.py              chargement gold, split temporel + validation, make_xy
    models.py            baselines rééquilibrées (LR / RF bornée / XGBoost)
    tuning.py            espace + objectif + étude Optuna (TPE, pruning, seed, timeout)
    carbon.py            wrapper CodeCarbon (OfflineEmissionsTracker, mix FR)
    explain.py           SHAP TreeExplainer (top features, summary/waterfall/dependence)
    evaluation.py        PR-AUC/AUC, CV temporelle, référence figée
    plots.py             figures (comparaison, Optuna, perf-vs-CO₂)
    tracking.py          suivi MLflow (backend SQLite)
  (orchestrator / *_orchestrator / models.py : ETL bronze→silver→gold, produit le dataset)
scripts/
  run_maintenance_pipeline.py   pipeline ML de bout en bout
reports/                 tableaux CSV, emissions.csv, figures/ (régénérables)
models/                  maintenance_best_h24.joblib (modèle retenu, ~33 Mo)
```

> Volet Deep Learning (vision/anomalies) **exclu** de ce livrable ML.
> Les dépendances DL restent listées dans `pyproject.toml` (tensorflow…) mais ne
> sont pas utilisées par le code ML ; elles peuvent être retirées si besoin.

## Installation

```bash
uv sync
```

Base PostgreSQL requise (identifiants via `.env` : DB_USER/DB_PASSWORD/DB_HOST/DB_PORT/DB_NAME).

## Rejouer la pipeline ML

```bash
# données → baselines → [Optuna] → CodeCarbon → arbitrage → SHAP → sauvegarde
uv run python scripts/run_maintenance_pipeline.py --horizon 24 --tune --n-trials 40
```

Graine fixée (`config.RANDOM_SEED`) et chemins centralisés → deux exécutions donnent
le même résultat, quel que soit le dossier de lancement. Options : `--horizon`,
`--tune`, `--n-trials`, `--timeout`, `--val-frac`, `--threshold`, `--no-mlflow`.

## Décisions clés (Partie E)

- **Green AI** : Random Forest bornée (200 arbres, `max_depth=16`) → artefact 33 Mo
  (vs 350 Mo à 500 arbres illimités) pour une PR-AUC identique (~0.60 val, 0.596 test).
- **Signal faible** : gain du tuning modeste ; importance SHAP **diffuse** (top-5 ≈ 46 %
  du |SHAP|). Candidat v1 = modèle honnête et parcimonieux, régénérable via le pipeline.

Voir `reports/CARTOGRAPHIE_REFACTOR.md` (Étape 10 : mapping cellule → module).
