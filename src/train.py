"""Séparation des hôtes, entraînement et sauvegarde des modèles.

Usage : python -m src.train [--rebuild]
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
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (  # noqa: E402
    CITIES,
    FORM_PATH,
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
from src.forest_variants import FORM_FEATURES, HIDDEN, MORE, forest_pipeline  # noqa: E402
from src.preprocessing import build_datasets  # noqa: E402
from src.webapp_artifacts import MODEL_COLUMNS, build_webapp_artifacts  # noqa: E402

log = logging.getLogger("train")
TARGET = "price"
PREDICTIONS_PATH = MODELS_DIR / "test_predictions.csv"

# Le modèle retenu est choisi parmi les familles enseignées dans le cours (régressions
# linéaires, Random Forest). Le Gradient Boosting, hors programme, reste un point de
# comparaison mesuré sur les mêmes annonces.
COURSE_FAMILIES: tuple[str, ...] = ("Linéaire", "Random Forest")
COURSE_FORM_MODELS: tuple[str, ...] = ("Random Forest",)
BENCHMARK = "HistGradientBoosting — log(prix)"


def select_course_model(results: pd.DataFrame) -> str:
    """Meilleur modèle (MAE de validation) parmi les familles vues en cours."""
    course = results[results["famille"].isin(COURSE_FAMILIES)]
    return str(course.sort_values("mae").iloc[0]["modèle"])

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

    model_view = add_features(model_view)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    history.to_parquet(HISTORY_PATH, index=False)
    model_view.to_parquet(TRAIN_VIEW_PATH, index=False)
    journal_path.write_text(json.dumps(journal, indent=2, default=str), encoding="utf-8")
    return history, model_view, journal


def listing_ids(df: pd.DataFrame) -> pd.Series:
    """Compare les identifiants sans arrondir les grands entiers Airbnb."""
    ids = df["id"].astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    if not ids.str.fullmatch(r"[0-9]+", na=False).all():
        raise ValueError("Séparation impossible : identifiants manquants ou invalides.")
    return ids.str.lstrip("0")


def split_data(df: pd.DataFrame, test_size: float = TEST_SIZE
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Découpage simple en deux groupes. Le projet utilise split_by_host."""
    if not listing_ids(df).is_unique:
        raise ValueError("Chaque annonce doit avoir un identifiant unique et non vide.")
    if "host_id" in df:
        if df.host_id.isna().any():
            raise ValueError("Identifiant hôte manquant.")
        _, reserved = train_test_split(df.host_id.unique(), test_size=test_size,
                                       random_state=RANDOM_STATE)
        mask = df.host_id.isin(reserved)
        train, test = df[~mask], df[mask]
    else:
        train, test = train_test_split(df, test_size=test_size, random_state=RANDOM_STATE,
                                       stratify=df["city"])
    return train.reset_index(drop=True), test.reset_index(drop=True)

# ---------------------------------------------------------------------------
# Modèles
# ---------------------------------------------------------------------------

def split_by_host(df):
    """Toutes les annonces d’un même hôte restent dans le même groupe."""
    if not listing_ids(df).is_unique or df["host_id"].isna().any():
        raise ValueError("Il faut un hôte connu et une ligne par annonce.")

    hosts = df["host_id"].astype("int64")
    unique = np.sort(hosts.unique())
    dev, test = train_test_split(unique, test_size=0.15, random_state=RANDOM_STATE)
    dev, calibration = train_test_split(dev, test_size=10 / 85, random_state=RANDOM_STATE)
    train, validation = train_test_split(dev, test_size=0.20, random_state=RANDOM_STATE)
    return tuple(df.loc[hosts.isin(group)].reset_index(drop=True)
                 for group in (train, validation, calibration, test))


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


def boosting(columns):
    numeric = [col for col in columns if col not in CATEGORICAL_FEATURES]
    return Pipeline([
        ("prep", tree_preprocessor(numeric=numeric)),
        ("model", HistGradientBoostingRegressor(
            max_iter=800, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=20,
            l2_regularization=1.0, categorical_features=list(range(len(CATEGORICAL_FEATURES))),
            random_state=RANDOM_STATE)),
    ])


def select_form(train, validation):
    """Sélection séparée car les informations disponibles à la saisie sont limitées."""
    candidates = {
        "Random Forest": _log_target(forest_pipeline("Formulaire")),
        "HistGradientBoosting": _log_target(boosting(FORM_FEATURES)),
    }
    scores = {}
    for name, model in candidates.items():
        model.fit(train[FORM_FEATURES], train.price)
        pred = model.predict(validation[FORM_FEATURES])
        scores[name] = mean_absolute_error(validation.price, pred)
    # Choix parmi les modèles du cours ; le score du boosting reste affiché pour comparaison.
    best = min(COURSE_FORM_MODELS, key=scores.get)
    return candidates[best], best, scores


def model_zoo() -> dict[str, dict]:
    """Regroupe les modèles et les variables utilisées pour chacun."""
    simple = Pipeline([("impute", SimpleImputer(strategy="median")),
                       ("model", LinearRegression())])
    baseline = Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler()), ("model", LinearRegression())])
    models = {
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
    }

    # On change un réglage à la fois, en gardant les mêmes annonces.
    for leaf, fraction, log_price in [(3, 0.5, False), (3, 0.5, True),
                                      (1, 0.5, True), (1, 0.8, True)]:
        forest = forest_pipeline("Standard", leaf, fraction)
        target = "log(prix)" if log_price else "prix"
        name = f"Random Forest — {target}, feuille ≥ {leaf}, {fraction:.0%} des variables"
        models[name] = {
            "family": "Random Forest", "target": target, "features": ALL_FEATURES,
            "estimator": _log_target(forest) if log_price else forest,
        }
    # Comparaison finale à 150 arbres. Les trois familles ont été explorées à 60 arbres.
    for variant, leaf, fraction in [
        ("Standard", 3, 0.5), ("Calendrier", 2, 0.4), ("Détails", 4, 0.6)
    ]:
        name = f"Random Forest — {variant}, tirage 100 %"
        models[name] = {
            "family": "Random Forest", "target": "log(prix)",
            "features": ALL_FEATURES + MORE if variant == "Calendrier" else ALL_FEATURES,
            "estimator": _log_target(forest_pipeline(variant, leaf, fraction, 1.0)),
        }
    for target in ["prix", "log(prix)"]:
        estimator = boosting(ALL_FEATURES)
        models[f"HistGradientBoosting — {target}"] = {
            "family": "Gradient Boosting", "target": target, "features": ALL_FEATURES,
            "estimator": estimator if target == "prix" else _log_target(estimator),
        }
    return models


def train_and_evaluate(train: pd.DataFrame, test: pd.DataFrame,
                       names: list[str] | None = None) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Compare les modèles sur les mêmes annonces."""
    # Le notebook peut aussi fournir directement deux jeux sans passer par split_data.
    communs = listing_ids(test).isin(listing_ids(train))
    if communs.any():
        raise ValueError(
            f"Annonces déjà vues en apprentissage dans le test ({communs.sum()} lignes)."
        )

    if "host_id" in train or "host_id" in test:
        for group in (train, test):
            if "host_id" not in group or group.host_id.isna().any():
                raise ValueError("Identifiant hôte manquant.")
        if test.host_id.astype("int64").isin(train.host_id.astype("int64")).any():
            raise ValueError("Un hôte est présent dans les deux groupes.")

    zoo = model_zoo()
    rows, fitted = [], {}
    preds = test[["id", "city", "neighbourhood_cleansed", "room_type", "accommodates",
                  TARGET]].copy()
    for name, spec in zoo.items():
        if names and name not in names:
            continue
        t0 = time.perf_counter()
        est = spec["estimator"]
        est.fit(train[spec["features"]], train[TARGET])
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


def feature_importance(model, data):
    """Mesurer la hausse de MAE quand on mélange une colonne à la fois."""
    sample = data.sample(min(1500, len(data)), random_state=RANDOM_STATE)
    names = list(model.feature_names_in_)
    scores = permutation_importance(
        model, sample[names], sample.price, scoring="neg_mean_absolute_error",
        n_repeats=3, random_state=RANDOM_STATE)
    values = scores.importances_mean.clip(min=0)
    imp = pd.DataFrame({"variable": names, "importance": values})
    imp["importance_pct"] = 100 * values / max(values.sum(), 1e-12)
    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)
    return imp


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


def save_artifacts(best_name: str, best_model, form_model, form_name, form_scores,
                   benchmark: dict,
                   results: pd.DataFrame,
                   simple_city: pd.DataFrame, preds: pd.DataFrame, importance: pd.DataFrame,
                   model_view: pd.DataFrame,
                   journal: dict, sizes: dict, final: dict, form: dict,
                   ratios: dict, form_ratios: dict) -> None:
    """Sérialise le pipeline gagnant + métadonnées JSON + prédictions test complet."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, PIPELINE_PATH, compress=3)
    joblib.dump(form_model, FORM_PATH, compress=3)
    log_target = isinstance(best_model, TransformedTargetRegressor)
    meta = {
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "best_model": best_name,
        "selection_rule": "meilleure MAE de validation parmi les modèles vus en cours "
                          "(régressions linéaires, Random Forest)",
        "benchmark_model": BENCHMARK,
        "benchmark_test_metrics": benchmark,
        "form_model": form_name,
        "form_validation_mae": form_scores,
        "target_transform": "log1p" if log_target else "none",
        "features": list(best_model.feature_names_in_),
        "form_features": FORM_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": [c for c in best_model.feature_names_in_
                             if c not in CATEGORICAL_FEATURES],
        "split_by_host": sizes,
        "n_train": len(model_view),
        "test_metrics": final,
        "form_metrics": form,
        "n_test": sizes["test"],
        "n_listings": sum(sizes.values()),
        "cities": CITIES,
        "results": results.round(4).to_dict(orient="records"),
        "simple_regression_by_city": simple_city.round(4).to_dict(orient="records"),
        "feature_importance": importance.head(30).round(4).to_dict(orient="records"),
        "interval_ratios": form_ratios,
        "full_interval_ratios": ratios,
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
            "Régression multiple v2 (toutes variables)", best_name, BENCHMARK, "form"]
    (preds[list(dict.fromkeys(c for c in cols if c in preds))]
     .round(2).to_csv(PREDICTIONS_PATH, index=False))


def form_inputs(test, defaults):
    """Simuler les champs absents du formulaire avec les médianes de l'apprentissage."""
    X = test[ALL_FEATURES].copy()
    for col in HIDDEN:
        X[col] = test.city.map({city: row[col] for city, row in defaults.items()})
    X.loc[X.number_of_reviews == 0, "reviews_per_month"] = 0
    return X


def evaluate_prices(test, predicted, ratios):
    """Mesurer aussi la proportion de prix qui tombent dans la fourchette."""
    report = regression_metrics(test.price, predicted)
    bounds = pd.DataFrame(ratios).T.loc[test.city].to_numpy()
    covered = test.price.between(predicted * bounds[:, 0], predicted * bounds[:, 1])
    report["coverage_pct"] = round(100 * covered.mean(), 2)
    report["within_20_euros_pct"] = round(100 * (abs(test.price - predicted) <= 20).mean(), 2)
    report["by_city"] = {}
    for city, group in test.groupby("city"):
        mask = test.city == city
        report["by_city"][city] = {
            "n": len(group), "mae": mean_absolute_error(group.price, predicted[mask]),
            "coverage_pct": round(100 * covered[mask].mean(), 2),
        }
    return report


def run(rebuild: bool = False) -> dict:
    history, df, journal = prepare_data(rebuild=rebuild)
    train, validation, calibration, test = split_by_host(df)
    sizes = dict(train=len(train), validation=len(validation),
                 calibration=len(calibration), test=len(test))

    # On choisit le modèle sur la validation. Le test reste de côté.
    results = train_and_evaluate(train, validation)[0]
    best = select_course_model(results)
    log.info("Choix sur validation (modèles du cours) : %s", best)

    # On peut maintenant inclure les annonces de validation dans l’apprentissage.
    dev = pd.concat([train, validation], ignore_index=True)
    baselines = list(MODEL_COLUMNS)
    _, fitted, cal_preds = train_and_evaluate(dev, calibration, names=[*baselines, best, BENCHMARK])
    model = fitted[best]
    ratios = interval_ratios(cal_preds, best)
    form_model, form_name, form_scores = select_form(train, validation)
    form_model.fit(dev[FORM_FEATURES], dev.price)
    cal_preds["form"] = form_model.predict(calibration[FORM_FEATURES])
    form_ratios = interval_ratios(cal_preds, "form")

    # On évalue les deux modèles sur le test sans modifier les réglages.
    preds = test[["id", "city", "neighbourhood_cleansed", "room_type",
                  "accommodates", TARGET]].copy()
    specs = model_zoo()
    for name, estimator in fitted.items():
        cols = specs[name]["features"]
        preds[name] = estimator.predict(test[cols]).clip(min=0)
    preds["form"] = form_model.predict(test[FORM_FEATURES]).clip(min=0)
    final = evaluate_prices(test, preds[best].to_numpy(), ratios)
    benchmark = evaluate_prices(test, preds[BENCHMARK].to_numpy(),
                                interval_ratios(cal_preds, BENCHMARK))
    log.info("Benchmark hors programme %s : MAE %.2f €", BENCHMARK, benchmark["mae"])
    form = evaluate_prices(test, preds["form"].to_numpy(), form_ratios)
    log.info("MAE finale %.2f € | formulaire %.2f €", final["mae"], form["mae"])

    simple_city = simple_regression_by_city(dev, test)
    save_artifacts(best, model, form_model, form_name, form_scores, benchmark, results,
                   simple_city,
                   preds, feature_importance(model, dev),
                   dev, journal, sizes, final, form, ratios, form_ratios)
    build_webapp_artifacts(history, dev, preds, best)
    return {"results": results, "best": best, "simple_city": simple_city, "test": final}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Entraînement des modèles de prix AirBnB")
    parser.add_argument("--rebuild", action="store_true", help="reconstruire data/processed")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = run(rebuild=args.rebuild)
    pd.set_option("display.width", 160)
    print("Comparaison sur la validation")
    print(out["results"][["modèle", "r2", "rmse", "mae", "median_ape", "fit_s"]]
          .round(3).to_string(index=False))
    print("Test final", out["test"])
    print(f"\nMeilleur modèle : {out['best']} → {PIPELINE_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
