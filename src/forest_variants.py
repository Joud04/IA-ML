"""Variantes sans prix de voisins. On part uniquement des champs de l'annonce."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.config import RANDOM_STATE
from src.features import ALL_FEATURES, NUMERIC_FEATURES, tree_preprocessor

# Champs absents du formulaire. Une forêt dédiée peut s'en passer entièrement.
HIDDEN = [
    "availability_30", "availability_90", "availability_365", "host_listings_count",
    "number_of_reviews_ltm", "reviews_per_month", "collection_month",
    "review_scores_accuracy", "review_scores_cleanliness", "review_scores_checkin",
    "review_scores_communication", "review_scores_location", "review_scores_value",
]
FORM_FEATURES = [col for col in ALL_FEATURES if col not in HIDDEN]
MORE = ["maximum_nights", "availability_60", "host_total_listings_count"]
EXTRA = ["days_31_90", "days_91_365", "recent_share", "beds_per_guest", "reviews_age"]


def add_details(df):
    return df.assign(
        days_31_90=df.availability_90 - df.availability_30,
        days_91_365=df.availability_365 - df.availability_90,
        recent_share=df.number_of_reviews_ltm / df.number_of_reviews.clip(lower=1),
        beds_per_guest=df.beds / df.accommodates.clip(lower=1),
        reviews_age=df.number_of_reviews / df.reviews_per_month.replace(0, np.nan),
    )


def forest_pipeline(variant, leaf=3, fraction=0.5, sample=0.7, trees=150):
    steps = []
    numeric = NUMERIC_FEATURES
    if variant == "Détails":
        steps.append(("details", FunctionTransformer(add_details)))
        numeric = NUMERIC_FEATURES + EXTRA
    elif variant == "Calendrier":
        numeric = NUMERIC_FEATURES + MORE
    elif variant == "Formulaire":
        numeric = [col for col in NUMERIC_FEATURES if col not in HIDDEN]
    elif variant != "Standard":
        raise ValueError(f"Variante inconnue : {variant}")
    steps.extend([
        ("prep", tree_preprocessor(numeric=numeric)),
        ("model", RandomForestRegressor(
            n_estimators=trees, min_samples_leaf=leaf, max_features=fraction,
            max_samples=sample, n_jobs=6, random_state=RANDOM_STATE)),
    ])
    return Pipeline(steps)
