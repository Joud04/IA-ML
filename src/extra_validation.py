"""Comparaisons complémentaires après sélection du modèle principal."""
import json

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor

from src.config import MODELS_DIR, RANDOM_STATE, TRAIN_VIEW_PATH
from src.features import ALL_FEATURES, linear_preprocessor, tree_preprocessor
from src.train import regression_metrics, split_by_host


def compare_extra(train, validation):
    if train.host_id.isin(validation.host_id).any() or train.id.isin(validation.id).any():
        raise ValueError("Un hôte ou une annonce apparaît dans les deux groupes.")
    scores = {}
    neighbors = pd.Series(index=validation.index, dtype=float)
    for city, group in validation.groupby("city"):
        base = train[train.city == city]
        prep = linear_preprocessor()
        X = prep.fit_transform(base[ALL_FEATURES])
        knn = KNeighborsRegressor(n_neighbors=20, weights="distance", algorithm="brute")
        knn.fit(X, np.log1p(base.price))
        neighbors.loc[group.index] = np.expm1(knn.predict(prep.transform(group[ALL_FEATURES])))
    scores["KNN (20 voisins)"] = regression_metrics(validation.price, neighbors)

    # La moyenne et l'écart-type sont calculés uniquement sur l'apprentissage.
    y = np.log1p(train.price)
    for family, prep in [("arbre", tree_preprocessor()), ("réseau", linear_preprocessor())]:
        X = prep.fit_transform(train[ALL_FEATURES])
        Z = prep.transform(validation[ALL_FEATURES])
        if family == "arbre":
            models = {
                f"Arbre (minimum {size} annonces par feuille)": DecisionTreeRegressor(
                    min_samples_leaf=size, random_state=RANDOM_STATE)
                for size in (5, 20, 50)
            }
        else:
            models = {
                f"Réseau de neurones {layers}": MLPRegressor(
                    hidden_layer_sizes=layers, early_stopping=True, max_iter=100,
                    batch_size=256, random_state=RANDOM_STATE)
                for layers in [(64,), (128, 64)]
            }
        for name, model in models.items():
            model.fit(X, (y - y.mean()) / y.std())
            pred = np.expm1(model.predict(Z) * y.std() + y.mean()).clip(15, 1000)
            scores[name] = regression_metrics(validation.price, pred)
    return scores


def main():
    train, validation, _, _ = split_by_host(pd.read_parquet(TRAIN_VIEW_PATH))
    report = {"n_train": len(train), "n_validation": len(validation),
              "scores": compare_extra(train, validation)}
    (MODELS_DIR / "extra_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(pd.DataFrame(report["scores"]).T.round(3))


if __name__ == "__main__":
    main()
