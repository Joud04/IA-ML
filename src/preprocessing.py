"""Prétraitement des annonces Inside Airbnb (chapitres 2, 3 et 6 du cours).

Chargement multi-villes / multi-dates, sélection des colonnes, typage, doublons,
valeurs manquantes et filtrage des valeurs aberrantes.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    BOOL_COLUMNS,
    CITIES,
    MANIFEST_PATH,
    PRICE_MAX,
    PRICE_MIN,
    RAW_DIR,
    REVIEW_SCORE_COLUMNS,
    SELECTED_COLUMNS,
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 2. Collecte : chargement & fusion
# ---------------------------------------------------------------------------

def list_raw_files(raw_dir: Path = RAW_DIR) -> list[tuple[str, str, Path]]:
    """Liste (city, date, chemin) de tous les listings.csv.gz collectés."""
    files = []
    for path in sorted(raw_dir.glob("*/*/listings.csv.gz")):
        city, date = path.parent.parent.name, path.parent.name
        if city in CITIES:
            files.append((city, date, path))
    return files


def load_all_listings(raw_dir: Path = RAW_DIR, usecols: list[str] | None = None) -> pd.DataFrame:
    """Charge et concatène tous les snapshots en ajoutant `city` et `snapshot_date`."""
    frames = []
    for city, date, path in list_raw_files(raw_dir):
        df = pd.read_csv(path, compression="gzip", low_memory=False,
                         usecols=(lambda c: c in usecols) if usecols else None)
        df.insert(1, "city", city)
        df.insert(2, "snapshot_date", pd.Timestamp(date))
        frames.append(df)
        log.info("chargé %s %s : %s", city, date, df.shape)
    if not frames:
        raise FileNotFoundError(f"Aucun listings.csv.gz dans {raw_dir} — lancer la collecte.")
    return pd.concat(frames, ignore_index=True)


def schema_report(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Compare le schéma (colonnes) de chaque fichier au schéma de référence."""
    rows, reference = [], None
    for city, date, path in list_raw_files(raw_dir):
        cols = list(pd.read_csv(path, compression="gzip", nrows=0).columns)
        reference = reference or cols
        rows.append({
            "city": city, "snapshot_date": date, "n_cols": len(cols),
            "missing_vs_ref": sorted(set(reference) - set(cols)),
            "extra_vs_ref": sorted(set(cols) - set(reference)),
            "identical_to_ref": cols == reference,
        })
    return pd.DataFrame(rows)


def load_manifest() -> pd.DataFrame:
    """Inventaire de la collecte (manifest.json) sous forme de DataFrame."""
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return pd.DataFrame(data["files"])

# ---------------------------------------------------------------------------
# 3d. Conversion des types
# ---------------------------------------------------------------------------

def clean_price(series: pd.Series) -> pd.Series:
    """`"$1,234.00"` → 1234.0. Enlève `$`, `€`, `,` et espaces — aucun tronquage."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = (series.astype("string")
               .str.replace(r"[\$€,\s ]", "", regex=True)
               .replace("", pd.NA))
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


_HALF_BATH = re.compile(r"half", re.IGNORECASE)
_NUMBER = re.compile(r"(\d+(?:\.\d+)?)")


def parse_bathrooms_text(series: pd.Series) -> pd.Series:
    """`"1.5 shared baths"` → 1.5 ; `"Half-bath"` → 0.5 ; manquant → NaN."""
    def _parse(value) -> float:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return np.nan
        text = str(value)
        match = _NUMBER.search(text)
        if match:
            return float(match.group(1))
        return 0.5 if _HALF_BATH.search(text) else np.nan
    return series.map(_parse).astype(float)


def is_shared_bath(series: pd.Series) -> pd.Series:
    """1 si la salle de bain est partagée (`shared` dans bathrooms_text)."""
    return series.astype("string").str.contains("shared", case=False, na=False).astype(int)


def to_binary(series: pd.Series) -> pd.Series:
    """Booléens Inside Airbnb `t`/`f` → 1/0 (NaN conservé)."""
    mapping = {"t": 1, "f": 0, "true": 1, "false": 0, True: 1, False: 0}  # 1/0 ≡ True/False
    return series.map(lambda v: mapping.get(v.lower() if isinstance(v, str) else v, np.nan)
                      ).astype(float)


def convert_types(df: pd.DataFrame) -> pd.DataFrame:
    """Applique toutes les conversions de type du chapitre 3d."""
    out = df.copy()
    out["price"] = clean_price(out["price"])
    parsed = parse_bathrooms_text(out["bathrooms_text"])
    out["bathrooms"] = pd.to_numeric(out.get("bathrooms"), errors="coerce").fillna(parsed)
    out["bath_shared"] = is_shared_bath(out["bathrooms_text"])
    for col in BOOL_COLUMNS:
        out[col] = to_binary(out[col])
    out["snapshot_date"] = pd.to_datetime(out["snapshot_date"])
    # trimestre commun aux 4 villes (les dates de scraping diffèrent de quelques jours)
    out["snapshot_quarter"] = out["snapshot_date"].dt.to_period("Q").astype(str)
    out["id"] = out["id"].astype("int64")
    return out

# ---------------------------------------------------------------------------
# 3a / 3b. Sélection & doublons
# ---------------------------------------------------------------------------

def select_columns(df: pd.DataFrame, columns: list[str] = SELECTED_COLUMNS) -> pd.DataFrame:
    """Conserve les variables prédictives clés (supprime URLs, textes libres, scraping)."""
    keep = [c for c in columns if c in df.columns]
    missing = sorted(set(columns) - set(keep))
    if missing:
        log.warning("Colonnes absentes : %s", missing)
    return df[keep].copy()


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Supprime les doublons exacts (amenities hors calcul : liste textuelle)."""
    before = len(df)
    out = df.drop_duplicates()
    return out.reset_index(drop=True), before - len(out)


def latest_snapshot_per_id(df: pd.DataFrame) -> pd.DataFrame:
    """Vue modèle : une ligne par logement (`id`), snapshot avec prix le plus récent.

    Évite qu'un même logement, observé à plusieurs dates, se retrouve à la fois
    dans le train et le test (fuite de données).
    """
    # priorité : prix renseigné, puis date la plus récente
    tmp = df.assign(_has_price=df["price"].notna())
    tmp = tmp.sort_values(["_has_price", "snapshot_date"], ascending=[False, False])
    return (tmp.drop_duplicates("id", keep="first").drop(columns="_has_price")
            .sort_values(["city", "id"]).reset_index(drop=True))

# ---------------------------------------------------------------------------
# 3c. Valeurs manquantes
# ---------------------------------------------------------------------------

def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Nombre et pourcentage de NaN par colonne (triés décroissants)."""
    n = df.isna().sum()
    return (pd.DataFrame({"n_missing": n, "pct_missing": (100 * n / len(df)).round(2)})
            .query("n_missing > 0").sort_values("pct_missing", ascending=False))


GROUP_MEDIAN_COLUMNS: list[str] = ["bedrooms", "beds", "bathrooms", *REVIEW_SCORE_COLUMNS]


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Imputation raisonnée (médiane groupée city × room_type, 'Non renseigné', 0).

    `price` n'est **jamais** imputé : c'est la cible.
    """
    out = df.copy()
    out["has_reviews"] = (out["number_of_reviews"].fillna(0) > 0).astype(int)
    for col in GROUP_MEDIAN_COLUMNS:
        if col not in out:
            continue
        grp = out.groupby(["city", "room_type"])[col].transform("median")
        out[col] = out[col].fillna(grp).fillna(out[col].median())
    out["reviews_per_month"] = out["reviews_per_month"].fillna(0.0)
    for col in ["minimum_nights", "maximum_nights"]:
        out[col] = out[col].fillna(out.groupby("city")[col].transform("median"))
    for col in ["host_is_superhost", "instant_bookable", "has_availability"]:
        out[col] = out[col].fillna(0).astype(int)
    for col in ["host_listings_count", "host_total_listings_count"]:
        out[col] = out[col].fillna(out[col].median())
    for col in ["property_type", "room_type", "neighbourhood_cleansed", "bathrooms_text"]:
        out[col] = out[col].fillna("Non renseigné")
    out["amenities"] = out["amenities"].fillna("[]")
    return out

# ---------------------------------------------------------------------------
# 6. Valeurs aberrantes
# ---------------------------------------------------------------------------

def iqr_bounds(series: pd.Series, k: float = 1.5) -> tuple[float, float]:
    """Bornes de Tukey [Q1 - k·IQR, Q3 + k·IQR]."""
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def filter_outliers(df: pd.DataFrame, price_min: float = PRICE_MIN,
                    price_max: float = PRICE_MAX) -> pd.DataFrame:
    """Filtre argumenté : prix dans [15 €, 1000 €], capacité 1–16, min_nights ≤ 365,
    chambres ≤ 10, salles de bain ≤ 8. Ces bornes éliminent erreurs de saisie et
    biens d'exception non représentatifs sans couper la queue réaliste du marché.
    """
    mask = (
        df["price"].between(price_min, price_max)
        & df["accommodates"].between(1, 16)
        & (df["minimum_nights"].isna() | (df["minimum_nights"] <= 365))
        & (df["bedrooms"].fillna(0) <= 10)
        & (df["bathrooms"].fillna(0) <= 8)
    )
    return df.loc[mask].reset_index(drop=True)


def clip_minimum_nights(df: pd.DataFrame, upper: int = 30) -> pd.DataFrame:
    """Plafonne minimum_nights (beaucoup de locations moyen terme à 30–90 nuits)."""
    out = df.copy()
    out["minimum_nights"] = out["minimum_nights"].clip(upper=upper)
    out["maximum_nights"] = out["maximum_nights"].clip(upper=1125)
    return out

# ---------------------------------------------------------------------------
# Pipeline complet
# ---------------------------------------------------------------------------

def build_datasets(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Construit (historique multi-dates nettoyé, vue modèle 1 ligne/id, journal).

    L'historique garde toutes les dates (analyse temporelle) ; la vue modèle
    sert à l'entraînement IA sans fuite.
    """
    journal: dict = {}
    raw = load_all_listings(raw_dir, SELECTED_COLUMNS)
    journal["loaded_shape"] = raw.shape
    df = select_columns(raw)
    journal["selected_shape"] = df.shape
    df, n_dup = drop_exact_duplicates(df)
    journal["exact_duplicates_removed"] = n_dup
    df = convert_types(df)
    journal["price_missing_pct"] = round(100 * df["price"].isna().mean(), 2)
    # Les médianes de l’observatoire ne servent jamais au modèle.
    history = impute_missing(df)
    journal["history_shape"] = history.shape

    return history, prepare_listings(df, journal), journal


def prepare_listings(df, journal):
    """Sélectionner la dernière observation avec prix dans la période fournie."""
    model_view = latest_snapshot_per_id(df)
    model_view["has_reviews"] = (model_view["number_of_reviews"].fillna(0) > 0).astype(int)
    model_view["reviews_per_month"] = model_view["reviews_per_month"].fillna(0)
    for col in ["host_is_superhost", "instant_bookable"]:
        model_view[col] = model_view[col].fillna(0).astype(int)
    for col in ["room_type", "property_type", "neighbourhood_cleansed"]:
        model_view[col] = model_view[col].fillna("Non renseigné")
    journal["unique_listings"] = len(model_view)
    model_view = model_view[model_view["price"].notna()]
    journal["with_price"] = len(model_view)
    model_view = filter_outliers(model_view)
    model_view = clip_minimum_nights(model_view)
    journal["model_view_shape"] = model_view.shape
    return model_view
