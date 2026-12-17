"""Configuration centrale du projet AirBnB (chemins, villes, constantes)."""
from __future__ import annotations

from pathlib import Path

ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = ROOT_DIR / "models"
DOCS_DIR: Path = ROOT_DIR / "docs"
FIGURES_DIR: Path = DOCS_DIR / "figures"

MANIFEST_PATH: Path = RAW_DIR / "manifest.json"
INVENTORY_PATH: Path = DOCS_DIR / "inventaire_donnees.csv"
HISTORY_PATH: Path = PROCESSED_DIR / "listings_history.parquet"
TRAIN_VIEW_PATH: Path = PROCESSED_DIR / "listings_model_v2.parquet"
PIPELINE_PATH: Path = MODELS_DIR / "airbnb_price_pipeline.joblib"
FORM_PATH: Path = MODELS_DIR / "airbnb_form.joblib"
METRICS_PATH: Path = MODELS_DIR / "model_metrics.json"

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20

# slug Inside Airbnb -> libellé affiché
CITIES: dict[str, str] = {
    "bordeaux": "Bordeaux",
    "lyon": "Lyon",
    "paris": "Paris",
    "pays-basque": "Pays Basque",
}

# Centre de référence de chaque territoire (lat, lon) pour dist_center_km
CITY_CENTERS: dict[str, tuple[float, float]] = {
    "bordeaux": (44.8425, -0.5747),     # Place de la Comédie
    "lyon": (45.7578, 4.8320),          # Place Bellecour
    "paris": (48.8566, 2.3522),         # Hôtel de Ville
    "pays-basque": (43.4832, -1.5586),  # Biarritz centre
}

# Bornes de prix retenues (€/nuit) après analyse des valeurs aberrantes
PRICE_MIN: float = 15.0
PRICE_MAX: float = 1000.0

# Colonnes conservées après la sélection (chapitre 3a)
SELECTED_COLUMNS: list[str] = [
    "id", "host_id", "city", "snapshot_date", "property_type", "room_type", "accommodates",
    "bathrooms_text", "bathrooms", "bedrooms", "beds", "amenities",
    "neighbourhood_cleansed", "latitude", "longitude", "minimum_nights",
    "maximum_nights", "has_availability", "availability_30", "availability_60",
    "availability_90", "availability_365", "number_of_reviews", "number_of_reviews_ltm",
    "reviews_per_month", "review_scores_rating", "review_scores_accuracy",
    "review_scores_cleanliness", "review_scores_checkin", "review_scores_communication",
    "review_scores_location", "review_scores_value", "host_is_superhost",
    "host_listings_count", "host_total_listings_count", "instant_bookable", "price",
]

BOOL_COLUMNS: list[str] = ["has_availability", "host_is_superhost", "instant_bookable"]

REVIEW_SCORE_COLUMNS: list[str] = [
    "review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness",
    "review_scores_checkin", "review_scores_communication", "review_scores_location",
    "review_scores_value",
]

# Cas fil rouge du cours : « Cœur Vieux Lyon et Centre Ville »
VIEUX_LYON_EXAMPLE: dict = {
    "city": "lyon",
    "neighbourhood_cleansed": "5e Arrondissement",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
    "accommodates": 4,
    "bedrooms": 2,
    "beds": 2,
    "bathrooms": 1.0,
    "review_scores_rating": 4.79,
    "number_of_reviews": 58,
    "latitude": 45.7622,
    "longitude": 4.8271,
}
