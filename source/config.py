"""Configuration centralisée du projet : chemins, graine, mix carbone.

**Aucun chemin en dur ailleurs dans le code.** Tous les chemins sont dérivés de
``PROJECT_ROOT`` (racine du dépôt, calculée relativement à ce fichier) — le code
tourne donc quel que soit le dossier de lancement, sur la machine du collègue comme
en CI. Les modules et les scripts importent ces constantes plutôt que d'écrire un
chemin littéral.

    from source import config
    model_path = config.MODELS_DIR / "xgb_h24.json"
"""
from __future__ import annotations

from pathlib import Path

# Racine du dépôt = parent du paquet ``source/`` (deux niveaux au-dessus d'ici).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- Reproductibilité & éco-conception -------------------------------------- #
RANDOM_SEED = 42
COUNTRY_ISO_CODE = "FRA"  # mix électrique pour CodeCarbon (France, bas carbone)

# --- Répertoires ------------------------------------------------------------- #
DATA_DIR = PROJECT_ROOT / "datas"          # données tabulaires / exports
RAW_DIR = PROJECT_ROOT / "bottle"          # images MVTec AD (catégorie bottle)
MODELS_DIR = PROJECT_ROOT / "models"       # modèles entraînés sauvegardés
REPORTS_DIR = PROJECT_ROOT / "reports"     # tableaux CSV, emissions.csv
FIGURES_DIR = REPORTS_DIR / "figures"      # figures régénérables

# --- Backends de suivi (relatifs à la racine, pas au cwd) -------------------- #
MLFLOW_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
OPTUNA_STORAGE = f"sqlite:///{PROJECT_ROOT / 'optuna.db'}"


def ensure_dirs() -> None:
    """Crée les répertoires d'artefacts (idempotent). À appeler au début d'un script."""
    for d in (MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
