"""Contrôles des essais par hôte et du modèle du formulaire."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import FORM_PATH, METRICS_PATH, PIPELINE_PATH, TRAIN_VIEW_PATH
from src.forest_variants import FORM_FEATURES, HIDDEN, MORE
from src.local_prices import NearbyMedian
from src.train import COURSE_FAMILIES, COURSE_FORM_MODELS, PREDICTIONS_PATH, split_by_host
from src.tune_forest import folds


def test_folds_keep_hosts_together():
    data = pd.DataFrame({"id": range(40), "host_id": np.arange(40) // 2})
    seen = []
    for train, validation in folds(data):
        assert set(train.host_id).isdisjoint(validation.host_id)
        seen.extend(validation.id)
    assert sorted(seen) == list(data.id)


def test_folds_reject_repeated_listing():
    data = pd.DataFrame({"id": [1, 1, 2], "host_id": [3, 4, 5]})
    with pytest.raises(ValueError, match="unique"):
        list(folds(data))


def test_local_prices_exclude_the_whole_host():
    # Deux logements par hôte. Les deux prix changent, leur référence doit rester identique.
    data = pd.DataFrame({"city": "lyon", "room_type": "Private room", "accommodates": 2,
                         "latitude": 45.7 + np.arange(20) / 1000, "longitude": 4.8})
    hosts = np.arange(20) // 2
    prices = np.arange(20, dtype=float)
    before = NearbyMedian(5).fit_transform(data, prices, hosts)
    prices[hosts == 4] += 500
    after = NearbyMedian(5).fit_transform(data, prices, hosts)
    mask = hosts == 4
    assert np.isfinite(before.local_median[mask]).all()
    np.testing.assert_allclose(before.local_median[mask], after.local_median[mask])


def test_form_excludes_hidden_fields():
    assert set(FORM_FEATURES).isdisjoint(HIDDEN + MORE + ["price", "host_id", "id"])
    assert {"city", "accommodates", "latitude", "longitude"}.issubset(FORM_FEATURES)


@pytest.mark.skipif(not TRAIN_VIEW_PATH.exists() or not FORM_PATH.exists(),
                    reason="Entraîner les deux modèles avant ce contrôle")
def test_saved_models_reproduce_test_predictions():
    meta = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    scores = meta["form_validation_mae"]
    assert meta["form_model"] == min(COURSE_FORM_MODELS, key=scores.get)
    course = [row for row in meta["results"] if row["famille"] in COURSE_FAMILIES]
    assert meta["best_model"] == min(course, key=lambda row: row["mae"])["modèle"]
    data = pd.read_parquet(TRAIN_VIEW_PATH)
    test = split_by_host(data)[-1].sample(150, random_state=42)
    saved = pd.read_csv(PREDICTIONS_PATH).set_index("id").loc[test.id]
    for path, columns, name in [(PIPELINE_PATH, meta["features"], meta["best_model"]),
                                (FORM_PATH, FORM_FEATURES, "form")]:
        model = joblib.load(path)
        assert list(model.feature_names_in_) == columns
        predicted = model.predict(test[columns])
        np.testing.assert_allclose(predicted, saved[name], rtol=0, atol=0.0051)


def test_extra_models_exclude_shared_hosts():
    from src.extra_validation import compare_extra

    train = pd.DataFrame({"id": [1], "host_id": [20]})
    with pytest.raises(ValueError, match="hôte"):
        compare_extra(train, train.assign(id=2))


def test_selection_keeps_course_models():
    from src.train import select_course_model

    results = pd.DataFrame({
        "modèle": ["Boosting", "Forêt", "Linéaire"],
        "famille": ["Gradient Boosting", "Random Forest", "Linéaire"],
        "mae": [50.0, 55.0, 70.0]})
    assert select_course_model(results) == "Forêt"
