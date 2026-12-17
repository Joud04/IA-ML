"""Comparer les prédictions déjà calculées, sans refaire de sélection sur le test."""
import json

import pandas as pd

from src.config import MODELS_DIR, TRAIN_VIEW_PATH
from src.predict import load_metadata
from src.train import BENCHMARK, PREDICTIONS_PATH, listing_ids, regression_metrics, split_by_host
from src.webapp_artifacts import MODEL_COLUMNS


def compare(test, predictions, best, extra=(BENCHMARK,)):
    ids = listing_ids(predictions)
    expected = listing_ids(test)
    if not ids.is_unique or set(ids) != set(expected):
        raise ValueError("Les annonces ne correspondent pas au test.")
    prices = test.set_index(expected).loc[ids, "price"].to_numpy()
    if (abs(predictions.price.to_numpy() - prices) > 0.0051).any():
        raise ValueError("Les prix ne correspondent pas aux annonces.")
    return {name: regression_metrics(prices, predictions[name])
            for name in [*MODEL_COLUMNS, best, *extra, "form"] if name in predictions}


def main():
    _, _, _, test = split_by_host(pd.read_parquet(TRAIN_VIEW_PATH))
    predictions = pd.read_csv(PREDICTIONS_PATH, dtype={"id": "string"})
    scores = compare(test, predictions, load_metadata()["best_model"])
    output = json.dumps(scores, indent=2, ensure_ascii=False)
    (MODELS_DIR / "comparison.json").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
