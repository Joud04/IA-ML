"""Tests unitaires et d'intégration du pipeline AirBnB."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FORM_PATH, METRICS_PATH, VIEUX_LYON_EXAMPLE  # noqa: E402
from src.features import (  # noqa: E402
    ALL_FEATURES,
    add_features,
    amenity_features,
    build_inference_frame,
    haversine_km,
)
from src.preprocessing import (  # noqa: E402
    clean_price,
    convert_types,
    drop_exact_duplicates,
    filter_outliers,
    impute_missing,
    latest_snapshot_per_id,
    parse_bathrooms_text,
    to_binary,
)
from src.train import regression_metrics, split_by_host, split_data, train_and_evaluate  # noqa: E402

# ---------------------------------------------------------------- prix & typage

@pytest.mark.parametrize("raw, expected", [
    ("$85.00", 85.0), ("$1,234.00", 1234.0), ("$12,500.50", 12500.5), (" $99 ", 99.0),
    ("€1 250,00".replace(",", "."), 1250.0),
])
def test_clean_price_formats(raw, expected):
    assert clean_price(pd.Series([raw])).iloc[0] == pytest.approx(expected)


def test_clean_price_no_truncation_above_1000():
    out = clean_price(pd.Series(["$1,000.00", "$2,345.67"]))
    assert out.tolist() == [1000.0, 2345.67]


def test_clean_price_missing_and_numeric():
    assert clean_price(pd.Series([None, ""])).isna().all()
    assert clean_price(pd.Series([10, 20.5])).tolist() == [10.0, 20.5]


@pytest.mark.parametrize("raw, expected", [
    ("1 bath", 1.0), ("1.5 shared baths", 1.5), ("2 baths", 2.0), ("Half-bath", 0.5),
    ("Shared half-bath", 0.5), ("0 baths", 0.0),
])
def test_parse_bathrooms_text(raw, expected):
    assert parse_bathrooms_text(pd.Series([raw])).iloc[0] == expected


def test_parse_bathrooms_text_missing():
    assert np.isnan(parse_bathrooms_text(pd.Series([None])).iloc[0])


def test_to_binary():
    out = to_binary(pd.Series(["t", "f", None, "T"]))
    assert out.iloc[0] == 1 and out.iloc[1] == 0 and np.isnan(out.iloc[2]) and out.iloc[3] == 1

# ---------------------------------------------------------------- jeu synthétique

def _raw_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "id": [1, 1, 2, 3, 4, 4],
        "city": ["lyon", "lyon", "paris", "bordeaux", "pays-basque", "pays-basque"],
        "snapshot_date": ["2026-06-22", "2026-09-17", "2026-09-16", "2026-09-17",
                          "2026-06-23", "2026-09-19"],
        "property_type": ["Entire rental unit"] * 6,
        "room_type": ["Entire home/apt"] * 5 + [None],
        "accommodates": [4, 4, 2, 3, 6, 6],
        "bathrooms_text": ["1 bath", "1 bath", "1 shared bath", None, "2 baths", "2 baths"],
        "bathrooms": [np.nan] * 6,
        "bedrooms": [2, 2, 1, np.nan, 3, 3], "beds": [2, 2, 1, 2, np.nan, 4],
        "amenities": ['["Wifi", "Kitchen"]', '["Wifi"]', '["Air conditioning", "Elevator"]',
                      None, '["Pool", "Free parking on premises"]', "[]"],
        "neighbourhood_cleansed": ["5e Arrondissement"] * 2 + ["Louvre", "Bordeaux Sud",
                                                               "Biarritz", "Biarritz"],
        "latitude": [45.76, 45.76, 48.86, 44.83, 43.48, 43.48],
        "longitude": [4.83, 4.83, 2.34, -0.57, -1.56, -1.56],
        "minimum_nights": [2, 2, 1, 3, 7, 400], "maximum_nights": [30] * 6,
        "has_availability": ["t", "t", "t", "f", "t", "t"],
        "availability_30": [5] * 6, "availability_60": [10] * 6, "availability_90": [20] * 6,
        "availability_365": [100] * 6, "number_of_reviews": [58, 60, 0, 10, 5, 6],
        "number_of_reviews_ltm": [10] * 6, "reviews_per_month": [1.2, 1.3, np.nan, .5, .2, .2],
        **{c: [4.79, 4.8, np.nan, 4.5, 4.9, 4.9] for c in [
            "review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness",
            "review_scores_checkin", "review_scores_communication", "review_scores_location",
            "review_scores_value"]},
        "host_is_superhost": ["f", "t", None, "f", "t", "t"],
        "host_listings_count": [1, 1, 3, 2, 1, 1], "host_total_listings_count": [1, 1, 3, 2, 1, 1],
        "instant_bookable": ["t", "t", "f", "f", "t", "t"],
        "price": ["$100.00", "$120.00", "$1,450.00", None, "$300.00", "$5.00"],
    })


def test_convert_and_impute_pipeline():
    df = impute_missing(convert_types(_raw_frame()))
    assert df["price"].iloc[2] == 1450.0
    assert df["bathrooms"].tolist()[:3] == [1.0, 1.0, 1.0]
    assert df["bath_shared"].tolist()[:3] == [0, 0, 1]
    assert df["price"].isna().sum() == 1, "la cible ne doit jamais être imputée"
    assert df.drop(columns="price").isna().sum().sum() == 0
    assert set(df["host_is_superhost"].unique()) <= {0, 1}


def test_drop_exact_duplicates():
    raw = pd.concat([_raw_frame(), _raw_frame().iloc[[0]]], ignore_index=True)
    out, n = drop_exact_duplicates(raw)
    assert n == 1 and len(out) == len(_raw_frame())


def test_latest_snapshot_per_id_unique_and_recent():
    df = convert_types(_raw_frame())
    view = latest_snapshot_per_id(df)
    assert view["id"].is_unique
    assert view.set_index("id").loc[1, "price"] == 120.0  # snapshot le plus récent


def test_latest_snapshot_prefers_rows_with_price():
    df = convert_types(_raw_frame())
    df.loc[1, "price"] = np.nan  # le plus récent n'a pas de prix
    view = latest_snapshot_per_id(df)
    assert view.set_index("id").loc[1, "price"] == 100.0


def test_filter_outliers_bounds():
    df = impute_missing(convert_types(_raw_frame()))
    out = filter_outliers(df[df.price.notna()])
    assert out["price"].between(15, 1000).all()
    assert 1450.0 not in out["price"].tolist() and 5.0 not in out["price"].tolist()

# ---------------------------------------------------------------- features

def test_haversine():
    assert haversine_km(45.76, 4.83, 45.76, 4.83) == pytest.approx(0.0)
    assert haversine_km(45.7578, 4.8320, 48.8566, 2.3522) == pytest.approx(392, abs=5)


def test_amenity_features():
    out = amenity_features(pd.Series(['["Wifi", "Kitchen", "Pool table"]', None]))
    assert out.loc[0, "amenities_count"] == 3 and out.loc[0, "has_wifi"] == 1
    assert out.loc[0, "has_kitchen"] == 1 and out.loc[0, "has_pool"] == 0
    assert out.loc[1, "amenities_count"] == 0


def test_add_features_distance():
    df = add_features(impute_missing(convert_types(_raw_frame())))
    assert {"dist_center_km", "amenities_count", "has_wifi"} <= set(df.columns)
    assert (df["dist_center_km"] < 5).all()


def test_build_inference_frame_has_all_features():
    X = build_inference_frame(VIEUX_LYON_EXAMPLE)
    assert list(X.columns) == ALL_FEATURES and len(X) == 1
    assert X["dist_center_km"].iloc[0] < 2

# ---------------------------------------------------------------- split & métriques

def test_split_has_no_id_leakage():
    df = pd.DataFrame({"id": range(200), "city": ["lyon", "paris"] * 100, "x": range(200)})
    train, test = split_data(df)
    assert not set(train.id) & set(test.id)
    assert len(test) == 40 and test.city.value_counts().tolist() == [20, 20]


def test_split_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="identifiant unique"):
        split_data(pd.DataFrame({"id": [1, 1, 2, 3, 4], "city": ["lyon"] * 5}))


def test_four_groups_keep_hosts_separate():
    df = pd.DataFrame({"id": range(400), "host_id": np.repeat(range(100), 4)})
    groups = split_by_host(df)
    assert [g.host_id.nunique() for g in groups] == [60, 15, 10, 15]
    assert sorted(pd.concat(groups).id) == list(df.id)
    seen = set()
    for group in groups:
        assert seen.isdisjoint(group.host_id)
        seen.update(group.host_id)


def test_same_host_with_different_listings_is_rejected():
    train = pd.DataFrame({"id": [1], "host_id": [12]})
    test = pd.DataFrame({"id": [2], "host_id": [12]})
    with pytest.raises(ValueError, match="hôte"):
        train_and_evaluate(train, test)


def test_future_prices_never_enter_training():
    from src.evaluate_future import temporal_split

    # Chaque annonce est proposée à 100 € en juin et 120 € en septembre.
    raw = pd.concat([_raw_frame().iloc[:2]] * 100, ignore_index=True)
    raw["id"] = np.repeat(range(100), 2)
    raw["host_id"] = raw.id // 2
    train, test = temporal_split(convert_types(raw))
    assert train.snapshot_date.max() < test.snapshot_date.min()
    assert train.price.eq(100).all() and test.price.eq(120).all()
    assert set(train.host_id).isdisjoint(test.host_id)
    assert set(train.id).isdisjoint(test.id)


def test_missing_values_are_preserved_before_splitting():
    from src.preprocessing import prepare_listings

    raw = convert_types(_raw_frame())
    raw.loc[raw.id == 1, "bedrooms"] = np.nan
    result = prepare_listings(raw, {})
    assert pd.isna(result.set_index("id").loc[1, "bedrooms"])


def test_target_is_not_a_feature():
    from src.features import ALL_FEATURES
    assert {"price", "host_id", "id"}.isdisjoint(ALL_FEATURES)
    assert not any(col.startswith("price_quote") for col in ALL_FEATURES)


def test_expected_regressors():
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression

    from src.train import model_zoo

    for spec in model_zoo().values():
        model = spec["estimator"]
        if isinstance(model, TransformedTargetRegressor):
            model = model.regressor
        allowed = (LinearRegression, RandomForestRegressor, HistGradientBoostingRegressor)
        assert isinstance(model.named_steps["model"], allowed)


def test_comparison_rejects_wrong_listings():
    from src.compare_models import compare

    test = pd.DataFrame({"id": [1, 2], "price": [50, 80]})
    with pytest.raises(ValueError, match="annonces"):
        compare(test, test.assign(id=[1, 1]), "modele")
    with pytest.raises(ValueError, match="prix"):
        compare(test, test.assign(price=[80, 50]), "modele")


@pytest.mark.parametrize("ids", [[1, 2, 3], [3, 4, 5], ["3", "4", "5"], [3.0, 4.0, 5.0]])
def test_evaluation_rejects_shared_listings(ids):
    train = pd.DataFrame({"id": [1, 2, 3]})
    with pytest.raises(ValueError, match="déjà vues en apprentissage"):
        train_and_evaluate(train, pd.DataFrame({"id": ids}))


def test_evaluation_rejects_missing_id():
    with pytest.raises(ValueError, match="identifiants manquants"):
        train_and_evaluate(pd.DataFrame({"id": [1, 2]}), pd.DataFrame({"id": [3, None]}))


def test_reported_mae_uses_only_test_prices():
    # En apprentissage, le prix vaut exactement 50 € par personne.
    df = pd.DataFrame({
        "id": [1, 2, 3, 4, 5], "city": "lyon", "neighbourhood_cleansed": "Centre",
        "room_type": "Entire home/apt", "accommodates": [1, 2, 3, 2, 3],
        "price": [50, 100, 150, 110, 180],
    })
    nom = "Régression linéaire simple (accommodates)"
    scores, _, predictions = train_and_evaluate(df.iloc[:3], df.iloc[3:], names=[nom])
    assert predictions["id"].tolist() == [4, 5]
    assert predictions[nom].tolist() == pytest.approx([100, 150])
    assert scores.iloc[0]["mae"] == pytest.approx(20)  # (10 + 30) / 2


def test_regression_metrics_perfect():
    m = regression_metrics([100, 200], [100, 200])
    assert m["r2"] == 1.0 and m["rmse"] == 0.0 and m["mae"] == 0.0

# ---------------------------------------------------------------- modèle entraîné

needs_model = pytest.mark.skipif(not (FORM_PATH.exists() and METRICS_PATH.exists()),
                                 reason="modèle non entraîné (python src/train.py)")


@needs_model
def test_saved_predictions_match_reserved_hosts():
    from src.config import TRAIN_VIEW_PATH
    from src.predict import load_metadata
    from src.train import PREDICTIONS_PATH

    meta = load_metadata()
    data = pd.read_parquet(TRAIN_VIEW_PATH)
    train, validation, calibration, test = split_by_host(data)
    for other in (train, validation, calibration):
        assert not test.host_id.isin(other.host_id).any()
        assert not test.id.isin(other.id).any()

    saved = pd.read_csv(PREDICTIONS_PATH).set_index("id")
    assert saved.index.is_unique
    assert set(saved.index) == set(test.id)
    actual = test.set_index("id").price.loc[saved.index]
    np.testing.assert_allclose(actual, saved.price, atol=0.0051)
    for column, report in [(meta["best_model"], "test_metrics"), ("form", "form_metrics")]:
        mae = (actual - saved[column]).abs().mean()
        assert mae == pytest.approx(meta[report]["mae"], abs=0.01)


@needs_model
def test_predict_vieux_lyon_plausible():
    from src.predict import predict_price
    out = predict_price(VIEUX_LYON_EXAMPLE)
    assert 40 < out["price"] < 500
    assert out["low"] < out["price"] < out["high"]


@needs_model
@pytest.mark.parametrize("city", ["bordeaux", "lyon", "paris", "pays-basque"])
def test_predict_each_city_and_monotonic_capacity(city):
    from src.predict import load_metadata, predict_price
    hood = load_metadata()["neighbourhoods"][city][0]
    base = {"city": city, "neighbourhood_cleansed": hood, "room_type": "Entire home/apt",
            "property_type": "Entire rental unit", "bedrooms": 1, "beds": 1}
    small = predict_price({**base, "accommodates": 2})["price"]
    big = predict_price({**base, "accommodates": 8, "bedrooms": 4, "beds": 5})["price"]
    assert 15 <= small <= 1000 and big > small


@needs_model
def test_explain_returns_contributions():
    from src.predict import explain
    df = explain(VIEUX_LYON_EXAMPLE, top=5)
    assert len(df) == 5 and {"variable", "effet_pct"} <= set(df.columns)


@needs_model
def test_unknown_category_does_not_crash():
    from src.predict import predict_price
    out = predict_price({**VIEUX_LYON_EXAMPLE, "neighbourhood_cleansed": "Quartier inconnu",
                         "property_type": "Soucoupe volante"})
    assert np.isfinite(out["price"]) and out["price"] > 0


@needs_model
def test_explain_vs_reference_lands_on_prediction():
    from src.predict import explain_vs_reference, predict_price
    ref = {"city": "lyon", "neighbourhood_cleansed": "3e Arrondissement",
           "room_type": "Entire home/apt", "property_type": "Entire rental unit"}
    wf = explain_vs_reference(VIEUX_LYON_EXAMPLE, ref)
    assert len(wf) == 7
    assert wf.attrs["prix_final"] == pytest.approx(predict_price(VIEUX_LYON_EXAMPLE)["price"],
                                                    rel=1e-6)
    assert wf.attrs["prix_reference"] == pytest.approx(predict_price(ref)["price"], rel=1e-6)

# ---------------------------------------------------------------- artefacts Web App

def test_webapp_artifacts_synthetic(tmp_path):
    from src.webapp_artifacts import build_webapp_artifacts
    hist = add_features(impute_missing(convert_types(_raw_frame())))
    view = latest_snapshot_per_id(hist)
    view = view[view.price.notna()].reset_index(drop=True)
    preds = view[["id", "city", "neighbourhood_cleansed", "room_type", "accommodates",
                  "price"]].copy()
    for name in ["Régression linéaire simple (accommodates)",
                 "Régression multiple v1 (baseline cours)",
                 "Régression multiple v2 (toutes variables)", "best"]:
        preds[name] = preds["price"] * 1.1
    paths = build_webapp_artifacts(hist, view, preds, "best", out_dir=tmp_path)
    assert len(paths) == 6 and all(p.exists() for p in paths.values())
    evo = pd.read_parquet(paths["evolution_trimestrielle"])
    assert evo["annonces"].sum() == len(hist)
    pt = pd.read_parquet(paths["predictions_test"])
    assert {"pred_simple", "pred_retenu", "residu", "tranche_prix"} <= set(pt.columns)
    kp = pd.read_parquet(paths["kpis_villes_quartiers"])
    assert set(kp["niveau"]) == {"ville", "quartier"}
