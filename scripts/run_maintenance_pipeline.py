#!/usr/bin/env python
"""Pipeline ML maintenance — rejoue tout l'enchaînement en une commande.

    charger données → construire modèles → entraîner (+ CodeCarbon) →
    [option] tuner Optuna → évaluer sur validation → tableau d'arbitrage →
    expliquer SHAP → sauvegarder le meilleur modèle + rapports

Le script **orchestre** les briques ``source.ml`` : il enchaîne, il ne calcule pas.
Tous les chemins viennent de ``source.config`` (aucun chemin en dur), la graine est
fixée, et le ``test`` reste **intouché** jusqu'à l'évaluation finale du modèle retenu.

Exemples ::

    uv run python scripts/run_maintenance_pipeline.py --horizon 24
    uv run python scripts/run_maintenance_pipeline.py --horizon 24 --tune --n-trials 40
    uv run python scripts/run_maintenance_pipeline.py --horizon 48 --tune --no-mlflow
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")  # pipeline non interactive : on sauvegarde, on n'affiche pas
import matplotlib.pyplot as plt
import pandas as pd
import shap
from joblib import dump

from source import config
from source.ml.carbon import emissions_table, track_emissions
from source.ml.data import load_train_test, make_xy, split_train_val
from source.ml.evaluation import score_proba
from source.ml.explain import top_features, tree_explainer
from source.ml.models import build_models
from source.ml.tuning import build_optuna_models, run_optuna


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline ML maintenance (InduSense B7)")
    p.add_argument("--horizon", type=int, default=24,
                   help="horizon de la cible label_incident_next_{h}h (défaut: 24)")
    p.add_argument("--tune", action="store_true",
                   help="lancer l'étude Optuna (sinon baselines seules)")
    p.add_argument("--n-trials", type=int, default=40,
                   help="budget d'essais Optuna pour XGBoost (défaut: 40)")
    p.add_argument("--timeout", type=float, default=None,
                   help="budget temps Optuna en secondes (borne l'étude)")
    p.add_argument("--val-frac", type=float, default=0.2,
                   help="part du train réservée à la validation (défaut: 0.2)")
    p.add_argument("--threshold", type=float, default=0.2,
                   help="seuil de décision pour la matrice de confusion (défaut: 0.2)")
    p.add_argument("--no-mlflow", action="store_true", help="désactiver le suivi MLflow")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config.ensure_dirs()
    h = args.horizon
    print(f"[config] seed={config.RANDOM_SEED} · horizon={h} · tune={args.tune}")

    # --- 1. Données : split temporel + validation (test intouché) ------------ #
    train, test = load_train_test()
    train_inner, val = split_train_val(train, val_frac=args.val_frac)
    X_tr, y_tr, feats = make_xy(train_inner, h)
    X_val, y_val, _ = make_xy(val, h, feats)
    X_test, y_test, _ = make_xy(test, h, feats)
    print(f"[data] train={len(X_tr)} val={len(X_val)} test={len(X_test)} · "
          f"features={len(feats)} · pannes(val)={int(y_val.sum())}")

    # --- 2. Candidats : baselines (+ tuné Optuna en option) ----------------- #
    # Les baselines constituent la **référence figée** (leurs lignes du tableau
    # d'arbitrage, isolées ci-dessous) : on ne les entraîne qu'une fois.
    candidates = build_models(y_tr)
    baseline_names = list(candidates)
    emissions_rows: list[dict] = []
    if args.tune:
        with track_emissions("optuna_study", output_dir=str(config.REPORTS_DIR)) as m_study:
            studies = run_optuna(train, horizon=h, n_trials_rf=15,
                                 n_trials_xgb=args.n_trials, timeout=args.timeout)
        emissions_rows.append(m_study)
        candidates.update(build_optuna_models(studies))
        best_cv = studies["XGBoost"].best_value
        print(f"[optuna] meilleure PR-AUC CV (XGBoost) = {best_cv:.4f}")

    # --- 3. Entraîner + mesurer CodeCarbon + évaluer sur validation --------- #
    fitted, rows = {}, []
    for name, model in candidates.items():
        with track_emissions(f"fit::{name}", output_dir=str(config.REPORTS_DIR)) as m:
            model.fit(X_tr, y_tr)
        fitted[name] = model
        row = score_proba(name, y_val, model.predict_proba(X_val)[:, 1], args.threshold)
        row.update({"kWh": m["kWh"], "gCO2eq": m["gCO2eq"], "durée_s": m["durée_s"]})
        rows.append(row)
        emissions_rows.append({**m, "étape": f"fit::{name}"})

    # --- 4. Référence figée + tableau d'arbitrage (perf vs coût) ------------ #
    recap = pd.DataFrame(rows).set_index("modèle")  # clés propres (pour MLflow)
    ref = (recap.loc[baseline_names, ["pr_auc", "roc_auc"]]
           .rename(columns={"pr_auc": "PR-AUC (val)", "roc_auc": "AUC (val)"}).round(5))
    print("\n[baseline] référence figée (val) — à battre :\n", ref)
    arbitrage = (
        recap[["pr_auc", "roc_auc", "durée_s", "kWh", "gCO2eq"]]
        .rename(columns={"pr_auc": "PR-AUC (val)", "roc_auc": "AUC (val)"})
        .sort_values("PR-AUC (val)", ascending=False)
        .round(5)
    )
    print("\n[arbitrage] performance vs coût (validation) :\n", arbitrage)
    arbitrage.to_csv(config.REPORTS_DIR / f"arbitrage_h{h}.csv")
    emissions_table(emissions_rows).to_csv(config.REPORTS_DIR / f"emissions_h{h}.csv")

    # --- 5. Modèle retenu : évaluation finale sur le test (intouché) -------- #
    best_name = arbitrage.index[0]
    best_model = fitted[best_name]
    test_metrics = score_proba(best_name, y_test, best_model.predict_proba(X_test)[:, 1],
                               args.threshold)
    print(f"\n[test] modèle retenu = {best_name} · "
          f"PR-AUC(test)={test_metrics['pr_auc']:.4f} · AUC(test)={test_metrics['roc_auc']:.4f}")

    # --- 6. Explicabilité SHAP (si modèle à base d'arbres) ------------------ #
    est = getattr(best_model, "named_steps", {})
    tree_like = hasattr(best_model, "feature_importances_") or (
        est and hasattr(list(est.values())[-1], "feature_importances_"))
    if tree_like:
        X_sample = X_val.sample(min(200, len(X_val)), random_state=config.RANDOM_SEED)
        _, shap_values = tree_explainer(best_model, X_sample)
        top = top_features(shap_values, n=10)
        top.to_csv(config.REPORTS_DIR / f"shap_top_features_h{h}.csv")
        print(f"\n[shap] top features ({best_name}) :\n", top)
        shap.plots.beeswarm(shap_values, max_display=15, show=False)
        plt.tight_layout()
        plt.savefig(config.FIGURES_DIR / f"shap_summary_h{h}.png", dpi=120, bbox_inches="tight")
        plt.close("all")
    else:
        print(f"\n[shap] {best_name} n'est pas à base d'arbres — SHAP TreeExplainer sauté.")

    # --- 7. Sauvegarde du modèle retenu ------------------------------------- #
    model_path = config.MODELS_DIR / f"maintenance_best_h{h}.joblib"
    dump({"model": best_model, "features": feats, "horizon": h,
          "test_metrics": test_metrics}, model_path)
    print(f"[save] modèle → {model_path}")

    # --- 8. Suivi MLflow ----------------------------------------------------- #
    if not args.no_mlflow:
        from source.ml.tracking import configure_mlflow, log_comparison
        configure_mlflow()
        log_comparison(recap, train_inner, horizon=h, threshold=args.threshold)
        print("[mlflow] runs loggés.")

    print("\n✅ Pipeline ML terminée.")


if __name__ == "__main__":
    main()
