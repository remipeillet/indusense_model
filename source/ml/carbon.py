"""Mesure de l'empreinte énergie / CO₂ d'un entraînement avec CodeCarbon.

On utilise ``OfflineEmissionsTracker`` (variante hors-ligne) : elle n'interroge
pas de service de géolocalisation et estime le CO₂ à partir du mix électrique du
pays passé en ``country_iso_code`` — ``"FRA"`` en salle (mix français bas carbone).

La même instrumentation sert au ML (maintenance) et au DL (auto-encodeur vision).
"""
from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter

import pandas as pd

from source import config

COUNTRY_ISO_CODE = config.COUNTRY_ISO_CODE


@contextmanager
def track_emissions(
    step: str,
    output_dir: str | None = None,
    country_iso_code: str = COUNTRY_ISO_CODE,
):
    """Contexte qui mesure l'empreinte du bloc et **renvoie ses métriques**.

    Usage ::

        with track_emissions("train_xgb") as m:
            model.fit(X, y)
        print(m["gCO2eq"])   # rempli à la sortie du bloc

    Le dict ``m`` est mis à jour à la fermeture du contexte avec
    ``étape / durée_s / kWh / gCO2eq``. Un ``emissions.csv`` est aussi écrit
    dans ``output_dir`` (append), agrégeable ensuite via :func:`read_emissions`.
    """
    from codecarbon import OfflineEmissionsTracker

    config.ensure_dirs()
    tracker = OfflineEmissionsTracker(
        project_name=step,
        output_dir=output_dir or str(config.REPORTS_DIR),
        country_iso_code=country_iso_code,
        log_level="error",
        save_to_file=True,
    )
    metrics: dict = {"étape": step}
    tracker.start()
    t0 = perf_counter()
    try:
        yield metrics
    finally:
        emissions_kg = tracker.stop() or 0.0
        data = tracker.final_emissions_data
        metrics.update(
            {
                "durée_s": round(perf_counter() - t0, 1),
                "kWh": round(getattr(data, "energy_consumed", 0.0), 6),
                "gCO2eq": round(emissions_kg * 1000, 3),
            }
        )


def measure(step: str, fn, output_dir: str | None = None, **kwargs) -> tuple:
    """Exécute ``fn()`` sous un tracker ; renvoie ``(résultat, métriques)``.

    Variante fonctionnelle de :func:`track_emissions` quand on veut aussi
    récupérer la valeur de retour du bloc mesuré (ex. la ``study`` Optuna).
    """
    with track_emissions(step, output_dir=output_dir, **kwargs) as metrics:
        result = fn()
    return result, metrics


def emissions_table(rows: list[dict], perf: dict[str, float] | None = None) -> pd.DataFrame:
    """Assemble le tableau ``étape → durée, kWh, gCO2eq [, perf]``.

    ``rows`` : les dicts de métriques renvoyés par :func:`track_emissions`.
    ``perf`` : ``{étape: score}`` optionnel (ex. PR-AUC obtenue) pour arbitrer
    la performance vs le coût.
    """
    df = pd.DataFrame(rows).set_index("étape")
    if perf:
        df["perf"] = pd.Series(perf)
    return df


def read_emissions(path: str = "emissions.csv") -> pd.DataFrame:
    """Relit et agrège un ``emissions.csv`` écrit par CodeCarbon.

    Renvoie une ligne par ``project_name`` (étape) : durée (s), énergie (kWh),
    CO₂ (gCO2eq), sommées si l'étape a été mesurée plusieurs fois.
    """
    raw = pd.read_csv(path)
    out = (
        raw.groupby("project_name")
        .agg(
            durée_s=("duration", "sum"),
            kWh=("energy_consumed", "sum"),
            gCO2eq=("emissions", lambda s: s.sum() * 1000),
        )
        .round({"durée_s": 1, "kWh": 6, "gCO2eq": 3})
    )
    out.index.name = "étape"
    return out
