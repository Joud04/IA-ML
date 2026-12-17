"""Recodage & feature engineering (chapitre 5 du cours) + préprocesseurs scikit-learn."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import CITY_CENTERS

EARTH_RADIUS_KM = 6371.0088

# Indicateurs d'équipements : nom -> fonction de test sur un équipement (minuscule)
AMENITY_FLAGS: dict[str, callable] = {
    "has_wifi": lambda a: "wifi" in a,
    "has_kitchen": lambda a: "kitchen" in a and "kitchenette" not in a,
    "has_ac": lambda a: "air conditioning" in a or a.startswith("ac ") or "central air" in a,
    "has_parking": lambda a: "parking" in a,
    "has_pool": lambda a: "pool" in a and "pool table" not in a,
    "has_washer": lambda a: a.startswith("washer") or "lave-linge" in a,
    "has_elevator": lambda a: "elevator" in a or "lift" == a,
    "has_workspace": lambda a: "workspace" in a,
}

CATEGORICAL_FEATURES: list[str] = [
    "city", "room_type", "property_type", "neighbourhood_cleansed",
]
NUMERIC_FEATURES: list[str] = [
    "accommodates", "bedrooms", "beds", "bathrooms", "bath_shared",
    "minimum_nights", "availability_30", "availability_90", "availability_365",
    "number_of_reviews", "number_of_reviews_ltm", "reviews_per_month", "has_reviews",
    "review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness",
    "review_scores_checkin", "review_scores_communication", "review_scores_location",
    "review_scores_value", "host_is_superhost", "host_listings_count", "instant_bookable",
    "collection_month", "bedrooms_per_guest", "bathrooms_per_guest",
    "latitude", "longitude", "dist_center_km", "amenities_count", *AMENITY_FLAGS,
]
ALL_FEATURES: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Baseline du cours (régression multiple v1)
BASELINE_FEATURES: list[str] = ["accommodates", "review_scores_rating", "reviews_per_month"]


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Distance orthodromique (km) — formule de Haversine, vectorisée."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def distance_to_center(df: pd.DataFrame) -> pd.Series:
    """Distance (km) de chaque annonce au centre de sa ville (`CITY_CENTERS`)."""
    centers = df["city"].map(CITY_CENTERS)
    lat_c = centers.map(lambda c: c[0] if isinstance(c, tuple) else np.nan)
    lon_c = centers.map(lambda c: c[1] if isinstance(c, tuple) else np.nan)
    return pd.Series(haversine_km(df["latitude"].to_numpy(float), df["longitude"].to_numpy(float),
                                  lat_c.to_numpy(float), lon_c.to_numpy(float)),
                     index=df.index, name="dist_center_km")


def parse_amenities(value) -> list[str]:
    """Chaîne JSON Inside Airbnb `["Wifi", "Kitchen"]` → liste en minuscules."""
    if isinstance(value, list):
        items = value
    elif isinstance(value, str) and value.strip():
        try:
            items = json.loads(value)
        except json.JSONDecodeError:
            items = value.strip("[]{}").replace('"', "").split(",")
    else:
        items = []
    return [str(i).strip().lower() for i in items if str(i).strip()]


def amenity_features(amenities: pd.Series) -> pd.DataFrame:
    """`amenities_count` + indicateurs binaires d'équipements clés."""
    parsed = amenities.map(parse_amenities)
    out = pd.DataFrame({"amenities_count": parsed.map(len)}, index=amenities.index)
    for name, test in AMENITY_FLAGS.items():
        out[name] = parsed.map(lambda items, t=test: int(any(t(a) for a in items)))
    return out


def add_ratios(df):
    for col in ["bedrooms", "bathrooms"]:
        df[col + "_per_guest"] = df[col] / df["accommodates"].clip(lower=1)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute toutes les variables recodées (équipements, distance au centre)."""
    out = df.copy()
    if "amenities" in out:
        out = out.drop(columns=[c for c in ["amenities_count", *AMENITY_FLAGS] if c in out])
        out = pd.concat([out, amenity_features(out["amenities"])], axis=1)
    out["dist_center_km"] = distance_to_center(out)
    if "snapshot_date" in out:
        out["collection_month"] = out["snapshot_date"].dt.month
    return add_ratios(out)


def build_inference_frame(records: list[dict] | dict) -> pd.DataFrame:
    """DataFrame prêt pour `pipeline.predict` à partir de saisies utilisateur.

    Les colonnes absentes sont créées à NaN (imputées par le pipeline).
    """
    df = pd.DataFrame([records] if isinstance(records, dict) else records)
    if "amenities" in df and not any(c in df for c in AMENITY_FLAGS):
        df = pd.concat([df, amenity_features(df["amenities"])], axis=1)
    if "dist_center_km" not in df and {"latitude", "longitude", "city"} <= set(df.columns):
        df["dist_center_km"] = distance_to_center(df)
    if "has_reviews" not in df and "number_of_reviews" in df:
        df["has_reviews"] = (df["number_of_reviews"].fillna(0) > 0).astype(int)
    for col in ALL_FEATURES:
        if col not in df:
            df[col] = np.nan
    df[CATEGORICAL_FEATURES] = df[CATEGORICAL_FEATURES].astype(object)
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].astype(float)
    return add_ratios(df)[ALL_FEATURES]

# ---------------------------------------------------------------------------
# Préprocesseurs (ColumnTransformer)
# ---------------------------------------------------------------------------

def linear_preprocessor(numeric: list[str] = NUMERIC_FEATURES,
                        categorical: list[str] = CATEGORICAL_FEATURES,
                        min_frequency: int = 20) -> ColumnTransformer:
    """Modèles linéaires : médiane + StandardScaler ; OneHotEncoder (modalités rares groupées)."""
    transformers = [("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                      ("scale", StandardScaler())]), numeric)]
    if categorical:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Non renseigné")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=min_frequency, sparse_output=False)),
        ]), categorical))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def tree_preprocessor(numeric: list[str] = NUMERIC_FEATURES,
                      categorical: list[str] = CATEGORICAL_FEATURES,
                      min_frequency: int = 20) -> ColumnTransformer:
    """Modèles d'arbres : OrdinalEncoder (catégorielles en tête), numériques bruts (NaN gérés)."""
    return ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                               encoded_missing_value=np.nan, min_frequency=min_frequency),
         categorical),
        ("num", "passthrough", numeric),
    ], verbose_feature_names_out=False)
