# Étape 10 — Cartographie notebook → `src/` (Partie D)

Règle des trois couches : le **notebook** explore/affiche (importe la logique) ·
`source/ml/` (+ `vision/`) contient la **logique testable** (renvoie des objets,
ne `print`/`plot` pas) · `scripts/` **orchestre** en une commande.

## ML — `gold_train_test.ipynb` → `source/ml/`

| Cellule (contenu) | Responsabilité | Module cible |
|---|---|---|
| Connexion PostgreSQL, `load_split`, `train`/`test` | chargement + split temporel | `data.py` (`load_split`, `load_train_test`) |
| découpe validation en queue de train | split val (test intouché) | `data.py` (`split_train_val`) |
| `make_xy`, colonnes non-features | features/cible par horizon | `data.py` (`make_xy`) |
| `missing_values` | diagnostic manquants | `data.py` |
| `build_models` (LR/RF/XGB rééquilibrés) | factory modèles baseline | `models.py` |
| entraînement + métriques test | fit + score | `evaluation.py` (`evaluate_models`, `score_proba`) |
| tableau de référence figé (val) | baseline PR-AUC/AUC | `evaluation.py` (`baseline_reference`) |
| CV temporelle | validation croisée | `evaluation.py` (`cross_validate_models`) |
| balayage seuil, matrices confusion, ROC/PR | **affichage** | reste au notebook (via `plots.py`) |
| RandomizedSearchCV / Optuna | recherche HP | `tuning.py` (`run_optuna`, `build_optuna_models`) |
| historique/importance/slice Optuna | **affichage** | notebook (via `plots.py`) |
| mesure énergie/CO₂ | éco-conception | `carbon.py` (`track_emissions`, `emissions_table`) |
| SHAP summary/waterfall/dependence | explicabilité | `explain.py` |
| logging MLflow | suivi | `tracking.py` |

## Point de coupe calcul / affichage

Une cellule qui fait *calcul + figure* se scinde : la fonction `src/` **renvoie**
les valeurs (scores, métriques, `Figure`) ; le notebook (ou le script) décide de
`plt.show()` / `savefig`. Aucun `print` décoratif ni chemin en dur dans `src/` :
tout chemin passe par `source/config.py`.
