"""Comparer les forêts sur trois groupes d'hôtes du seul jeu d'apprentissage."""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

from src.config import MODELS_DIR, RANDOM_STATE, TRAIN_VIEW_PATH
from src.features import ALL_FEATURES, tree_preprocessor
from src.forest_variants import MORE, forest_pipeline
from src.local_prices import NearbyMedian
from src.train import form_inputs, numeric_defaults, split_by_host

# nom, médiane locale, par ville, minimum par feuille, part des variables, part des lignes
CONFIGS = [
    ("Référence", False, False, 3, 0.5, 0.7),
    ("Par ville", False, True, 3, 0.5, 0.7),
    ("Proximité", True, False, 3, 0.5, 0.7),
    ("Proximité par ville", True, True, 3, 0.5, 0.7),
    ("Feuilles de 1", True, False, 1, 0.5, 0.7),
    ("Feuilles de 5", True, False, 5, 0.5, 0.7),
    ("Moins de variables", True, False, 3, 0.3, 0.7),
    ("Plus de variables", True, False, 3, 0.7, 0.7),
    ("Échantillon entier", True, False, 3, 0.5, 1.0),
    ("Sans proximité, 30 %", False, False, 3, 0.3, 0.7),
]


def folds(data):
    if data.id.duplicated().any() or data.host_id.isna().any():
        raise ValueError("Chaque annonce doit être unique et avoir un hôte.")
    for a, b in GroupKFold(3).split(data, groups=data.host_id):
        yield data.iloc[a], data.iloc[b]


def evaluate_fold(train, val):
    y = np.log1p(train.price.to_numpy())
    form = form_inputs(val, numeric_defaults(train))
    features = train[ALL_FEATURES]
    query = pd.concat([val[ALL_FEATURES], form], ignore_index=True)
    nearby = NearbyMedian()
    local = nearby.fit_transform(features, y, hosts=train.host_id)
    local_query = nearby.transform(query)
    rows = []
    for name, geo, by_city, leaf, fraction, sample in CONFIGS:
        estimations = np.full(len(query), np.nan)
        for city in sorted(train.city.unique()) if by_city else [None]:
            a = np.arange(len(train)) if city is None else np.flatnonzero(train.city == city)
            b = np.arange(len(query)) if city is None else np.flatnonzero(query.city == city)
            prep = tree_preprocessor()
            X = prep.fit_transform(features.iloc[a])
            Z = prep.transform(query.iloc[b])
            if geo:
                X = np.column_stack([X, local.local_median.iloc[a]])
                Z = np.column_stack([Z, local_query.local_median.iloc[b]])
            forest = RandomForestRegressor(
                n_estimators=60, min_samples_leaf=leaf, max_features=fraction,
                max_samples=sample, random_state=RANDOM_STATE, n_jobs=7)
            forest.fit(X, y[a])
            estimations[b] = np.expm1(forest.predict(Z))
        if not np.isfinite(estimations).all():
            raise ValueError("Prédiction manquante.")
        full, simulated = np.split(estimations, 2)
        error = abs(val.price - full)
        rows.append({"name": name, "mae": error.mean(),
                     "form": abs(val.price - simulated).mean(),
                     **error.groupby(val.city).mean().to_dict()})
        print(name, round(rows[-1]["mae"], 3), flush=True)
    return pd.DataFrame(rows)


def evaluate_details(train, val):
    rows = []
    form = form_inputs(val, numeric_defaults(train))
    for variant, leaf, fraction, sample in [
        ("Formulaire", 3, 0.5, 0.7),
        ("Détails", 3, 0.5, 0.7),
        ("Détails", 2, 0.4, 1.0),
        ("Détails", 4, 0.6, 1.0),
        ("Standard", 2, 0.4, 1.0),
        ("Standard", 3, 0.5, 1.0),
        ("Calendrier", 3, 0.5, 0.7),
        ("Calendrier", 2, 0.4, 1.0),
        ("Calendrier", 1, 0.5, 1.0),
    ]:
        model = forest_pipeline(variant, leaf, fraction, sample, trees=60)
        cols = ALL_FEATURES + MORE if variant == "Calendrier" else ALL_FEATURES
        model.fit(train[cols], np.log1p(train.price))
        full = np.expm1(model.predict(val[cols]))
        # Les trois champs supplémentaires du calendrier ne sont pas saisis.
        form_mae = np.nan
        if variant != "Calendrier":
            form_mae = abs(val.price - np.expm1(model.predict(form))).mean()
        error = abs(val.price - full)
        name = f"{variant} {leaf}/{fraction}/{sample}"
        rows.append({"name": name, "mae": error.mean(),
                     "form": form_mae,
                     **error.groupby(val.city).mean().to_dict()})
        print(name, round(rows[-1]["mae"], 3), round(rows[-1]["form"], 3), flush=True)
    return pd.DataFrame(rows)


def save_report(scores, count):
    # Les trois groupes ont la même importance (16 734 ou 16 735 annonces).
    scores = scores.sort_values(["fold", "name"]).round(4)
    if scores.duplicated(["fold", "name"]).any() or not scores.groupby("name").size().eq(3).all():
        raise ValueError("Il faut une mesure par variante et par groupe.")
    mean = scores.groupby("name")[["mae", "form"]].mean().sort_values("mae")
    report = {"n": count, "trees": 60,
              "mean": json.loads(mean.round(4).to_json(orient="index")),
              "folds": json.loads(scores.to_json(orient="records"))}
    MODELS_DIR.mkdir(exist_ok=True)
    (MODELS_DIR / "forest_cv.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(mean)


def main():
    train, _, _, _ = split_by_host(pd.read_parquet(TRAIN_VIEW_PATH))
    results = []
    for i, (learn, val) in enumerate(folds(train), 1):
        print("Groupe", i, len(learn), len(val), flush=True)
        for evaluate in (evaluate_fold, evaluate_details):
            results.append(evaluate(learn, val).assign(fold=i, n=len(val)))
    save_report(pd.concat(results, ignore_index=True), len(train))


if __name__ == "__main__":
    main()
