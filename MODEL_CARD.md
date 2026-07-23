---
license: other
license_name: proprietary-indusense
tags:
  - tabular-classification
  - predictive-maintenance
  - time-series
  - random-forest
  - green-ai
model-index:
  - name: maintenance_best_h24
    results:
      - task:
          type: tabular-classification
          name: Prédiction d'incident machine à 24 h
        metrics:
          - type: pr_auc
            value: 0.596
            name: PR-AUC (test)
          - type: roc_auc
            value: 0.765
            name: ROC-AUC (test)
          - type: recall
            value: 0.926
            name: Recall @seuil=0.2 (test)
          - type: precision
            value: 0.214
            name: Precision @seuil=0.2 (test)
---

# Model Card — InduSense · Prédiction d'incidents de maintenance (H24)

Modèle de **maintenance prédictive** : à partir des relevés capteurs horaires d'une
machine, il estime la probabilité qu'un **incident survienne dans les 24 heures**.
C'est un outil d'**aide à la priorisation** des inspections, pas un système de décision
automatique.

## Model Details

### Model Description

- **Developed by:** Rémi Peillet — projet InduSense *(à confirmer)*
- **Funded by [optional]:** InduSense *(à confirmer)*
- **Shared by [optional]:** InduSense
- **Model type:** Classifieur binaire tabulaire — `RandomForestClassifier`
  (scikit-learn), rééquilibré `class_weight="balanced"`
- **Language(s) (NLP):** N/A (données capteurs numériques, pas de texte)
- **License:** Propriétaire / interne InduSense (usage réservé au projet, pas de
  diffusion ouverte)
- **Finetuned from model [optional]:** N/A (entraîné *from scratch*)

### Model Sources [optional]

- **Repository:** https://github.com/remipeillet/indusense_model — module B7,
  `indusense_final/` (pipeline reproductible : `scripts/run_maintenance_pipeline.py`)
- **Paper [optional]:** N/A
- **Demo [optional]:** N/A

## Uses

### Direct Use

Scorer une ligne `gold_machine_hourly` (relevés capteurs agrégés d'une machine sur les
dernières 6/12/24 h + historique de maintenance) et obtenir une **probabilité
d'incident à 24 h**. Au **seuil retenu de 0.2**, le score sert à **prioriser les
inspections préventives** : les machines dont le score dépasse le seuil sont remontées
à un opérateur qui décide de l'intervention. **Un humain reste dans la boucle.**

### Downstream Use [optional]

- Alimenter un tableau de bord de maintenance (file d'inspection triée par risque).
- Déclencher une **alerte** vers un opérateur / une GMAO, à valider manuellement.
- Servir de brique dans une politique de maintenance plus large (combiné à des règles
  métier, seuils capteurs, calendriers d'entretien).

### Out-of-Scope Use

- ❌ **Décision automatique** : arrêt machine, ordre d'intervention ou coupure déclenchés
  sans validation humaine.
- ❌ **Sécurité des personnes / systèmes critiques** : le modèle n'est pas certifié pour
  garantir la sécurité (signal faible, faux négatifs résiduels).
- ❌ **Garantie contractuelle** ou engagement de disponibilité fondé sur le score.
- ❌ **Généralisation hors périmètre d'entraînement** : autres types de machines, autres
  capteurs, autre horizon que 24 h, ou données réelles si le modèle a été entraîné sur
  des données simulées (voir *Training Data*).

## Bias, Risks, and Limitations

- **Signal faible.** La PR-AUC de test (~0.60) est modeste et l'importance SHAP est
  **diffuse** (top-5 features ≈ 46 % du |SHAP| total) : aucune variable ne domine, le
  modèle capte une tendance faible plutôt qu'un déclencheur net.
- **Point de fonctionnement à fort rappel, faible précision.** Au seuil 0.2 :
  recall 0.93 mais precision 0.21 → **~4 alertes sur 5 sont de fausses alertes**
  (16 742 FP contre 4 555 vrais positifs sur le test). Le coût opérationnel des
  inspections inutiles doit être assumé.
- **Faux négatifs résiduels.** ~7 % des incidents (362 FN sur le test) ne sont pas
  anticipés : le modèle **ne remplace pas** la surveillance existante.
- **Données simulées.** Le modèle est entraîné sur des données **synthétiques de
  démonstration** : les performances ne préjugent en rien du comportement sur des
  données de production réelles.
- **Dérive temporelle.** Modèle figé ; capteurs, usure et régimes de fonctionnement
  évoluent → dégradation attendue dans le temps (voir Recommendations).

### Recommendations

- Utiliser le score **uniquement en aide à la décision**, jamais en automatique.
- **Communiquer le taux de fausses alertes** aux opérateurs pour calibrer la confiance :
  une alerte ≈ « machine à regarder en priorité », pas « panne certaine ».
- **Surveiller la dérive** (distribution des features, taux d'incident réel vs prédit)
  et **réentraîner** via le pipeline dès qu'elle apparaît.
- **Revalider sur données réelles** avant tout déploiement opérationnel.
- Ajuster le seuil (0.2 recall-first ↔ max-F1 ↔ min-coût) selon le coût métier
  réel FN vs FP.

> 🔎 **Lecteur non technique — quand faire confiance ?** Le modèle est bon pour *ne pas
> rater* une panne (il en attrape ~93 %), mais il **crie souvent au loup** : quand il
> alerte, il y a environ 1 chance sur 5 que la panne arrive vraiment. Il aide à décider
> *quelle machine inspecter en premier* — il ne dit jamais, seul, d'arrêter une machine.

## How to Get Started with the Model

```python
import joblib
import pandas as pd

bundle = joblib.load("models/maintenance_best_h24.joblib")
model, features, horizon = bundle["model"], bundle["features"], bundle["horizon"]

# X : DataFrame gold_machine_hourly restreint aux colonnes `features`, dans l'ordre
proba = model.predict_proba(X[features])[:, 1]   # probabilité d'incident à 24 h
alerte = proba >= 0.20                            # seuil de fonctionnement retenu
```

## Training Details

### Training Data

- **Source :** table `gold_machine_hourly` de la base InduSense (pipeline médaillon
  bronze → silver → gold), une ligne par machine et par heure.
- **Nature :** données **simulées / synthétiques** de démonstration (pas des mesures
  réelles) : **15 machines** sur **1 an** de relevés horaires.
- **Features (71) :** agrégats capteurs sur fenêtres 6/12/24 h (température, pression,
  tension, etc. — moyenne / écart-type / max) + historique de maintenance
  (`incident_count_*`, `severity_max_*`, `maintenance_count_30d`,
  `days_since_last_maintenance`).
- **Cible :** `label_incident_next_24h` (1 si incident dans les 24 h). **Classe positive
  rare** → modèles rééquilibrés.
- **Colonnes exclues :** identifiants, horodatage, bookkeeping et autres labels.

### Training Procedure

#### Preprocessing [optional]

- **Split temporel** (chronologique, jamais aléatoire) : `train` / `test` séparés par
  `split_set`, puis une **validation** taillée dans la queue du `train` (20 % des
  derniers *buckets*) — aucune fuite du futur. Le `test` reste **intouché** jusqu'à
  l'évaluation finale.
- Lignes au **label censuré (NaN)** exclues ; features castées en `float`.
- Colonnes de features figées sur le `train` et réappliquées au `test` (même ordre).

#### Training Hyperparameters

- **Model architecture:** `RandomForestClassifier`
- **n_estimators:** 200
- **max_depth:** 16  *(bornée — choix Green AI, voir plus bas)*
- **class_weight:** `balanced`
- **random_state:** 42 (`config.RANDOM_SEED`)
- **Training regime:** fp32, CPU

#### Speeds, Sizes, Times [optional]

- **Durée d'entraînement (fit) :** ~84 s (CPU)
- **Taille de l'artefact :** ~33 Mo (`maintenance_best_h24.joblib`)
- **Green AI :** forêt bornée (200 arbres, `max_depth=16`) → **33 Mo** au lieu de ~350 Mo
  (500 arbres illimités) pour une **PR-AUC équivalente**.

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

Ensemble `test` (`split_set = 'test'`), postérieur au `train`, **jamais vu** pendant
l'entraînement et le tuning.

#### Factors

Population de machines simulées, horizon de prédiction fixé à **24 h**.

#### Metrics

- **PR-AUC** (average precision) — métrique principale, adaptée à la **classe positive
  rare** (incidents).
- **ROC-AUC** — capacité de discrimination globale.
- **Recall / Precision / F1** au **seuil de fonctionnement 0.2**.
- Matrice de confusion (TN / FP / FN / TP).

### Results

**Sélection du modèle (validation, seuil 0.2)** — tableau d'arbitrage perf vs coût :

| Modèle | PR-AUC (val) | AUC (val) | durée (s) | kWh | gCO₂eq |
|---|---|---|---|---|---|
| **Random Forest** ✅ | **0.603** | 0.774 | 84.0 | 0.0011 | 0.061 |
| Régression logistique | 0.574 | 0.760 | 8.9 | 0.0001 | 0.006 |
| XGBoost | 0.558 | 0.734 | 25.2 | 0.0003 | 0.018 |

**Modèle retenu — performances sur le `test` (intouché), seuil = 0.2 :**

| Métrique | Valeur |
|---|---|
| PR-AUC | **0.596** |
| ROC-AUC | 0.765 |
| Recall | 0.926 |
| Precision | 0.214 |
| F1 | 0.348 |
| Accuracy | 0.359 |
| Matrice (TN / FP / FN / TP) | 5011 / 16742 / 362 / 4555 |

#### Summary

La Random Forest bornée est retenue : **meilleure PR-AUC** en validation comme en test
(~0.60), pour un coût carbone négligeable. Le point de fonctionnement (seuil 0.2)
**privilégie le rappel** — attraper les pannes — au prix d'un fort taux de fausses
alertes, cohérent avec un usage d'aide à la priorisation de maintenance préventive.

## Model Examination [optional]

Explicabilité **SHAP** (TreeExplainer). Top features par |SHAP| moyen :

| Feature | mean\|SHAP\| |
|---|---|
| `incident_count_24h` | 0.054 |
| `severity_max_24h` | 0.033 |
| `temperature_c_mean_24h` | 0.027 |
| `temperature_c_max_24h` | 0.025 |
| `incident_count_12h` | 0.013 |
| `severity_max_12h` | 0.010 |
| `temperature_c_max_12h` | 0.009 |
| `maintenance_count_30d` | 0.009 |
| `voltage_mean_v_mean_24h` | 0.009 |
| `days_since_last_maintenance` | 0.008 |

Importance **diffuse** (top-5 ≈ 46 % du signal) : l'historique récent d'incidents et la
température dominent légèrement, sans variable déclencheuse unique. Figure :
[`reports/figures/shap_summary_h24.png`](reports/figures/shap_summary_h24.png).

## Environmental Impact

Mesuré avec **CodeCarbon** (`OfflineEmissionsTracker`), mix électrique **France**
(`COUNTRY_ISO_CODE="FRA"`, bas carbone).

- **Hardware Type:** CPU (poste de travail local)
- **Hours used:** ~84 s pour l'entraînement du modèle retenu (~2 min pour l'ensemble
  des 3 baselines)
- **Cloud Provider:** N/A (exécution locale)
- **Compute Region:** France (mix électrique FR)
- **Carbon Emitted:** **~0.061 gCO₂eq** pour l'entraînement du modèle retenu
  (0.0011 kWh) — voir [`reports/emissions_h24.csv`](reports/emissions_h24.csv)

> Approche **Green AI** : la forêt bornée divise l'empreinte disque par ~10 sans perte de
> performance. Détail par étape dans `reports/emissions.csv`.

## Technical Specifications [optional]

### Model Architecture and Objective

Forêt aléatoire (200 arbres, profondeur ≤ 16) entraînée à minimiser l'impureté pour la
classification binaire « incident dans les 24 h », rééquilibrée pour la classe rare.

### Compute Infrastructure

#### Hardware

CPU local, multi-cœurs (`n_jobs=-1`).

#### Software

Python (voir `.python-version`), scikit-learn, XGBoost, SHAP, CodeCarbon, Optuna,
MLflow, SQLAlchemy/PostgreSQL. Dépendances figées dans `pyproject.toml` / `uv.lock`.

## Citation [optional]

**BibTeX:**

```bibtex
@misc{indusense_maintenance_h24,
  title  = {InduSense — Modèle de prédiction d'incidents de maintenance (H24)},
  author = {Peillet, Rémi},
  year   = {2026},
  note   = {Projet InduSense, module B7 — maintenance ML}
}
```

## Glossary [optional]

- **PR-AUC** : aire sous la courbe précision-rappel ; métrique de référence quand la
  classe positive est rare.
- **FN / FP** : faux négatif (panne ratée) / fausse alerte.
- **Horizon (H24)** : fenêtre de prédiction — incident dans les 24 h à venir.
- **Green AI** : conception limitant le coût énergie/CO₂ à performance égale.

## More Information [optional]

Pipeline reproductible (seed figée, chemins centralisés) :

```bash
uv run python scripts/run_maintenance_pipeline.py --horizon 24 --tune --n-trials 40
```

## Model Card Authors [optional]

Rémi Peillet *(à confirmer)*

## Model Card Contact

remi.peillet@aladom.fr

---
*Version du modèle : v1.0 (à confirmer) — model card générée pour le module B8.*
