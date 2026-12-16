"""Séparation Train/Test & modélisation (chapitre 7 du cours) + sérialisation.

Usage : python src/train.py [--rebuild]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (  # noqa: E402
    CITIES,
    HISTORY_PATH,
    METRICS_PATH,
    MODELS_DIR,
    PIPELINE_PATH,
    PROCESSED_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    TRAIN_VIEW_PATH,
)
from src.features import (  # noqa: E402
    ALL_FEATURES,
    BASELINE_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    add_features,
    linear_preprocessor,
    tree_preprocessor,
)
from src.preprocessing import build_datasets  # noqa: E402
from src.webapp_artifacts import WEBAPP_DIR, build_webapp_artifacts  # noqa: E402

log = logging.getLogger("train")
TARGET = "price"
PREDICTIONS_PATH = MODELS_DIR / "test_predictions.csv"

# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------

def prepare_data(rebuild: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Construit (ou recharge) l'historique et la vue modèle enrichie des features."""
    journal_path = PROCESSED_DIR / "preprocessing_journal.json"
    if not rebuild and HISTORY_PATH.exists() and TRAIN_VIEW_PATH.exists():
        journal = (json.loads(journal_path.read_text(encoding="utf-8"))
                   if journal_path.exists() else {})
        return pd.read_parquet(HISTORY_PATH), pd.read_parquet(TRAIN_VIEW_PATH), journal
    history, model_view, journal = build_datasets()
    history = add_features(history)
    model_view = add_features(model_view)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    history.to_parquet(HISTORY_PATH, index=False)
    model_view.to_parquet(TRAIN_VIEW_PATH, index=False)
    journal_path.write_text(json.dumps(journal, indent=2, default=str), encoding="utf-8")
    return history, model_view, journal


def split_data(df: pd.DataFrame, test_size: float = TEST_SIZE
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split 80/20 stratifié par ville. La vue modèle ayant des `id` uniques,
    aucun logement ne peut apparaître à la fois en train et en test."""
    assert df["id"].is_unique, "la vue modèle doit avoir un id unique (anti-fuite)"
    train, test = train_test_split(df, test_size=test_size, random_state=RANDOM_STATE,
                                   stratify=df["city"])
    return train.reset_index(drop=True), test.reset_index(drop=True)

# ---------------------------------------------------------------------------
# Modèles
# ---------------------------------------------------------------------------

def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """R², RMSE, MAE et erreur absolue relative médiane, toujours sur l'échelle € / nuit."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "median_ape": float(np.median(np.abs(y_pred - y_true) / y_true) * 100),
    }


def _log_target(regressor) -> TransformedTargetRegressor:
    return TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)


def model_zoo() -> dict[str, dict]:
    """Catalogue des modèles comparés : estimateur, variables, paramètres de fit."""
    n_cat = len(CATEGORICAL_FEATURES)
    cat_idx = list(range(n_cat))
    simple = Pipeline([("impute", SimpleImputer(strategy="median")),
                       ("model", LinearRegression())])
    baseline = Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler()), ("model", LinearRegression())])
    lgbm_params = dict(n_estimators=1500, learning_rate=0.03, num_leaves=127,
                       min_child_samples=20, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.7, reg_lambda=1.0, cat_smooth=10,
                       random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    hgb_params = dict(max_iter=800, learning_rate=0.05, max_leaf_nodes=63,
                      min_samples_leaf=20, l2_regularization=1.0,
                      categorical_features=cat_idx, random_state=RANDOM_STATE)
    return {
        "Régression linéaire simple (accommodates)": {
            "family": "Linéaire", "target": "prix", "features": ["accommodates"],
            "estimator": simple},
        "Régression multiple v1 (baseline cours)": {
            "family": "Linéaire", "target": "prix", "features": BASELINE_FEATURES,
            "estimator": baseline},
        "Régression multiple v2 (toutes variables)": {
            "family": "Linéaire", "target": "prix", "features": ALL_FEATURES,
            "estimator": Pipeline([("prep", linear_preprocessor()),
                                   ("model", LinearRegression())])},
        "Régression multiple v2 — log(prix)": {
            "family": "Linéaire", "target": "log(prix)", "features": ALL_FEATURES,
            "estimator": _log_target(Pipeline([("prep", linear_preprocessor()),
                                               ("model", LinearRegression())]))},
        "Ridge — log(prix)": {
            "family": "Linéaire régularisé", "target": "log(prix)", "features": ALL_FEATURES,
            "estimator": _log_target(Pipeline([("prep", linear_preprocessor()),
                                               ("model", Ridge(alpha=10.0))]))},
        "Random Forest — log(prix)": {
            "family": "Ensemble (bagging)", "target": "log(prix)", "features": ALL_FEATURES,
            "estimator": _log_target(Pipeline([
                ("prep", tree_preprocessor()),
                ("model", RandomForestRegressor(n_estimators=150, min_samples_leaf=3,
                                                max_features=0.5, max_samples=0.7,
                                                n_jobs=-1, random_state=RANDOM_STATE))]))},
        "HistGradientBoosting — prix": {
            "family": "Gradient Boosting", "target": "prix", "features": ALL_FEATURES,
            "estimator": Pipeline([("prep", tree_preprocessor()),
                                   ("model", HistGradientBoostingRegressor(**hgb_params))])},
        "HistGradientBoosting — log(prix)": {
            "family": "Gradient Boosting", "target": "log(prix)", "features": ALL_FEATURES,
            "estimator": _log_target(Pipeline([
                ("prep", tree_preprocessor()),
                ("model", HistGradientBoostingRegressor(**hgb_params))]))},
        "LightGBM — prix": {
            "family": "Gradient Boosting", "target": "prix", "features": ALL_FEATURES,
            "estimator": Pipeline([("prep", tree_preprocessor()),
                                   ("model", LGBMRegressor(**lgbm_params))]),
            "fit_params": {"model__categorical_feature": cat_idx}},
        "LightGBM — log(prix)": {
            "family": "Gradient Boosting", "target": "log(prix)", "features": ALL_FEATURES,
            "estimator": _log_target(Pipeline([("prep", tree_preprocessor()),
                                               ("model", LGBMRegressor(**lgbm_params))])),
            "fit_params": {"model__categorical_feature": cat_idx}},
    }


def train_and_evaluate(train: pd.DataFrame, test: pd.DataFrame,
                       names: list[str] | None = None) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Entraîne chaque modèle du zoo sur le même split ; renvoie métriques, modèles, prédictions."""
    zoo = model_zoo()
    rows, fitted = [], {}
    preds = test[["id", "city", "neighbourhood_cleansed", "room_type", "accommodates",
                  TARGET]].copy()
    for name, spec in zoo.items():
        if names and name not in names:
            continue
        t0 = time.perf_counter()
        est = spec["estimator"]
        est.fit(train[spec["features"]], train[TARGET], **spec.get("fit_params", {}))
        duration = time.perf_counter() - t0
        y_pred = np.clip(est.predict(test[spec["features"]]), 0, None)
        y_fit = np.clip(est.predict(train[spec["features"]]), 0, None)
        m_test, m_train = regression_metrics(test[TARGET], y_pred), regression_metrics(
            train[TARGET], y_fit)
        rows.append({"modèle": name, "famille": spec["family"], "cible": spec["target"],
                     "n_variables": len(spec["features"]),
                     "r2_train": m_train["r2"], "r2": m_test["r2"], "rmse": m_test["rmse"],
                     "mae": m_test["mae"], "median_ape": m_test["median_ape"],
                     "fit_s": round(duration, 1)})
        fitted[name] = est
        preds[name] = y_pred
        log.info("%-45s R²=%.3f RMSE=%.1f MAE=%.1f (%.0fs)", name, m_test["r2"],
                 m_test["rmse"], m_test["mae"], duration)
    results = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    return results, fitted, preds


def simple_regression_by_city(df_train: pd.DataFrame, df_test: pd.DataFrame) -> pd.DataFrame:
    """7a — régression `accommodates → price` par ville et globale (pente, R², RMSE, MAE)."""
    rows = []
    groups = [(CITIES[c], df_train[df_train.city == c], df_test[df_test.city == c])
              for c in CITIES] + [("Global", df_train, df_test)]
    for label, tr, te in groups:
        lr = LinearRegression().fit(tr[["accommodates"]], tr[TARGET])
        m = regression_metrics(te[TARGET], lr.predict(te[["accommodates"]]))
        rows.append({"ville": label, "intercept": lr.intercept_, "pente_€_par_voyageur":
                     lr.coef_[0], **m, "n_train": len(tr), "n_test": len(te)})
    return pd.DataFrame(rows)


def feature_importance(model, top: int | None = None) -> pd.DataFrame:
    """Importance des variables (gain LightGBM / impureté RF / |coef| linéaire)."""
    pipe = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    est, prep = pipe.named_steps["model"], pipe.named_steps.get("prep")
    names = list(prep.get_feature_names_out()) if prep is not None else list(pipe.feature_names_in_)
    if isinstance(est, LGBMRegressor):
        values = est.booster_.feature_importance(importance_type="gain")
    elif hasattr(est, "feature_importances_"):
        values = est.feature_importances_
    elif hasattr(est, "coef_"):
        values = np.abs(est.coef_)
    else:
        raise TypeError(f"importance indisponible pour {type(est).__name__}")
    imp = pd.DataFrame({"variable": names, "importance": values})
    imp["importance_pct"] = 100 * imp["importance"] / imp["importance"].sum()
    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)
    return imp.head(top) if top else imp


def interval_ratios(preds: pd.DataFrame, model_name: str,
                    q: tuple[float, float] = (0.10, 0.90)) -> dict[str, list[float]]:
    """Quantiles du ratio réel/prédit par ville → fourchette de confiance empirique 80 %."""
    ratio = preds[TARGET] / preds[model_name].clip(lower=1)
    out = {city: [float(x) for x in ratio[preds.city == city].quantile(list(q))]
           for city in CITIES}
    out["global"] = [float(x) for x in ratio.quantile(list(q))]
    return out


def reference_prices(df: pd.DataFrame) -> dict:
    """Prix médians de référence (ville, quartier) pour la comparaison dans l'app."""
    return {
        "city": df.groupby("city")[TARGET].median().round(1).to_dict(),
        "neighbourhood": {f"{c}|{n}": round(float(v), 1) for (c, n), v in
                          df.groupby(["city", "neighbourhood_cleansed"])[TARGET].median().items()},
    }


def numeric_defaults(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Médianes des variables numériques par ville : valeurs par défaut à l'inférence
    pour les champs non saisis (évite de transmettre des NaN atypiques au modèle)."""
    med = df.groupby("city")[NUMERIC_FEATURES].median()
    return {city: {k: float(v) for k, v in row.items()} for city, row in med.iterrows()}


def save_artifacts(best_name: str, best_model, results: pd.DataFrame, simple_city: pd.DataFrame,
                   preds: pd.DataFrame, importance: pd.DataFrame, model_view: pd.DataFrame,
                   journal: dict) -> None:
    """Sérialise le pipeline gagnant + métadonnées JSON + prédictions test (échantillon)."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, PIPELINE_PATH, compress=3)
    meta = {
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "best_model": best_name,
        "target_transform": "log1p" if "log" in best_name else "none",
        "features": ALL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "n_train": int(len(model_view) * (1 - TEST_SIZE)),
        "n_test": int(round(len(model_view) * TEST_SIZE)),
        "n_listings": int(len(model_view)),
        "cities": CITIES,
        "results": results.round(4).to_dict(orient="records"),
        "simple_regression_by_city": simple_city.round(4).to_dict(orient="records"),
        "feature_importance": importance.head(30).round(4).to_dict(orient="records"),
        "interval_ratios": interval_ratios(preds, best_name),
        "reference_prices": reference_prices(model_view),
        "category_levels": {c: sorted(model_view[c].dropna().unique().tolist())
                            for c in ["city", "room_type", "property_type"]},
        "neighbourhoods": {c: sorted(model_view.loc[model_view.city == c,
                                                    "neighbourhood_cleansed"].unique().tolist())
                           for c in CITIES},
        "numeric_defaults": numeric_defaults(model_view),
        "property_types_by_room": {r: model_view.loc[model_view.room_type == r, "property_type"]
                                   .value_counts().head(25).index.tolist()
                                   for r in model_view["room_type"].unique()},
        "preprocessing_journal": journal,
    }
    METRICS_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str),
                            encoding="utf-8")
    cols = ["id", "city", "neighbourhood_cleansed", "room_type", "accommodates", TARGET,
            "Régression linéaire simple (accommodates)", "Régression multiple v1 (baseline cours)",
            "Régression multiple v2 (toutes variables)", best_name]
    (preds[list(dict.fromkeys(c for c in cols if c in preds))]
     .sample(n=min(6000, len(preds)), random_state=RANDOM_STATE)
     .round(2).to_csv(PREDICTIONS_PATH, index=False))


def run(rebuild: bool = False) -> dict:
    """Pipeline complet : données → split → modèles → sélection → sauvegarde."""
    history, model_view, journal = prepare_data(rebuild=rebuild)
    log.info("historique %s | vue modèle %s", history.shape, model_view.shape)
    train, test = split_data(model_view)
    results, fitted, preds = train_and_evaluate(train, test)
    simple_city = simple_regression_by_city(train, test)
    best_name = results.iloc[0]["modèle"]  # critère : MAE (€) la plus faible
    importance = feature_importance(fitted[best_name])
    save_artifacts(best_name, fitted[best_name], results, simple_city, preds, importance,
                   model_view, journal)
    t0 = time.perf_counter()
    build_webapp_artifacts(history, model_view, preds, best_name)
    log.info("artefacts Web App écrits dans %s (%.1fs)", WEBAPP_DIR, time.perf_counter() - t0)
    return {"results": results, "best": best_name, "simple_city": simple_city}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Entraînement des modèles de prix AirBnB")
    parser.add_argument("--rebuild", action="store_true", help="reconstruire data/processed")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = run(rebuild=args.rebuild)
    pd.set_option("display.width", 160)
    print(out["results"][["modèle", "r2", "rmse", "mae", "median_ape", "fit_s"]]
          .round(3).to_string(index=False))
    print(f"\nMeilleur modèle : {out['best']} → {PIPELINE_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
