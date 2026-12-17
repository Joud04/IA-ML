"""Artefacts légers (Parquet) pour un démarrage instantané de la Web App.

Écrits dans `data/processed/webapp/` (ignoré par Git, régénérable) :

- `annonces_observatoire`   : 1 ligne / annonce × trimestre, colonnes compactes
                              → filtres globaux, observatoire, dynamique ;
- `evolution_trimestrielle` : ville × trimestre → courbes (chemin rapide sans filtre) ;
- `kpis_villes_quartiers`   : ville et ville × quartier → KPIs, médianes, centroïdes ;
- `echantillon_carte`       : ~12 000 logements stratifiés par ville → carte ;
- `logements_comparables`   : 1 ligne / logement de la vue modèle → plus proches voisins ;
- `predictions_test`        : 1 ligne / logement du test → réel vs prédit, erreurs.

Usage autonome (sans réentraîner) : python -m src.webapp_artifacts
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (  # noqa: E402
    HISTORY_PATH,
    METRICS_PATH,
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    TRAIN_VIEW_PATH,
)

log = logging.getLogger(__name__)
WEBAPP_DIR: Path = PROCESSED_DIR / "webapp"
MAP_SAMPLE_PER_CITY = 3000

# Trimestres Inside Airbnb → libellés lisibles (mois du scraping)
QUARTER_LABELS: dict[str, str] = {
    "2025Q4": "déc. 2025", "2026Q1": "mars 2026", "2026Q2": "juin 2026", "2026Q3": "sept. 2026",
}
PRICE_BANDS = [0, 60, 100, 150, 250, 400, 1000]
MODEL_COLUMNS = {
    "Régression linéaire simple (accommodates)": "pred_simple",
    "Régression multiple v1 (baseline cours)": "pred_multiple_v1",
    "Régression multiple v2 (toutes variables)": "pred_multiple_v2",
}


def _cat(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        df[c] = df[c].astype("category")
    return df


def observatoire_table(history: pd.DataFrame) -> pd.DataFrame:
    """Historique réduit aux colonnes utiles, types compacts (≈ 30× plus léger)."""
    out = pd.DataFrame({
        "city": history["city"],
        "quarter": history["snapshot_quarter"],
        "room_type": history["room_type"],
        "property_type": history["property_type"],
        "neighbourhood": history["neighbourhood_cleansed"],
        "price": history["price"].astype("float32"),
        "accommodates": history["accommodates"].astype("int16"),
        "rating": history["review_scores_rating"].astype("float32"),
        "superhost": history["host_is_superhost"].astype("int8"),
        "dispo_30": (history["availability_30"] > 0).astype("int8"),
        "availability_365": history["availability_365"].astype("int16"),
    })
    return _cat(out, ["city", "quarter", "room_type", "property_type", "neighbourhood"])


def evolution_table(obs: pd.DataFrame) -> pd.DataFrame:
    """Métriques ville × trimestre (toutes annonces, y compris sans prix)."""
    g = obs.assign(reservable=obs["price"].notna().astype(float),
                   occ=100 - obs["availability_365"] / 365 * 100)
    out = g.groupby(["city", "quarter"], observed=True).agg(
        annonces=("price", "size"), pct_reservables=("reservable", "mean"),
        prix_median=("price", "median"), prix_moyen=("price", "mean"),
        pct_dispo_30=("dispo_30", "mean"), occupation=("occ", "mean"),
        note_moyenne=("rating", "mean"), pct_superhost=("superhost", "mean"),
    ).reset_index()
    for c in ["pct_reservables", "pct_dispo_30", "pct_superhost"]:
        out[c] *= 100
    out["trimestre"] = out["quarter"].astype(str).map(QUARTER_LABELS)
    return out


def kpis_table(model_view: pd.DataFrame) -> pd.DataFrame:
    """Statistiques par ville (niveau='ville') et par quartier (niveau='quartier')."""
    def agg(g):
        return g.agg(
            logements=("price", "size"), prix_median=("price", "median"),
            prix_moyen=("price", "mean"), prix_q1=("price", lambda s: s.quantile(.25)),
            prix_q3=("price", lambda s: s.quantile(.75)),
            note_moyenne=("review_scores_rating", "mean"),
            pct_superhost=("host_is_superhost", "mean"),
            pct_entier=("room_type", lambda s: (s == "Entire home/apt").mean()),
            latitude=("latitude", "median"), longitude=("longitude", "median"),
        ).reset_index()
    villes = agg(model_view.groupby("city")).assign(niveau="ville", neighbourhood="")
    quart = agg(model_view.groupby(["city", "neighbourhood_cleansed"])).rename(
        columns={"neighbourhood_cleansed": "neighbourhood"}).assign(niveau="quartier")
    out = pd.concat([villes, quart], ignore_index=True)
    for c in ["pct_superhost", "pct_entier"]:
        out[c] *= 100
    modes = model_view.groupby("city").agg(
        room_type_mode=("room_type", lambda s: s.mode().iat[0]),
        property_type_mode=("property_type", lambda s: s.mode().iat[0]),
        neighbourhood_mode=("neighbourhood_cleansed", lambda s: s.mode().iat[0]))
    out = out.merge(modes, left_on="city", right_index=True, how="left")
    keys = ["niveau", "city", "neighbourhood"]
    return out[keys + [c for c in out.columns if c not in keys]]


COMPARABLE_COLUMNS = [
    "id", "city", "neighbourhood_cleansed", "room_type", "property_type", "accommodates",
    "bedrooms", "beds", "bathrooms", "price", "review_scores_rating", "number_of_reviews",
    "host_is_superhost", "latitude", "longitude", "dist_center_km", "amenities_count",
    "has_pool", "has_ac", "has_parking",
]


def comparables_table(model_view: pd.DataFrame) -> pd.DataFrame:
    """Vue modèle allégée : base de recherche des logements similaires."""
    out = model_view[COMPARABLE_COLUMNS].copy()
    # Affichage des comparables uniquement. Le modèle garde ses valeurs manquantes.
    for col in ["bedrooms", "bathrooms"]:
        out[col] = out[col].fillna(out.groupby("city")[col].transform("median"))
    for c in ["price", "review_scores_rating", "latitude", "longitude", "dist_center_km",
              "bathrooms", "bedrooms", "beds"]:
        out[c] = out[c].astype("float32")
    for c in ["accommodates", "number_of_reviews", "amenities_count"]:
        out[c] = out[c].astype("Int32")
    for c in ["host_is_superhost", "has_pool", "has_ac", "has_parking"]:
        out[c] = out[c].astype("int8")
    return _cat(out, ["city", "neighbourhood_cleansed", "room_type", "property_type"])


def map_sample(comparables: pd.DataFrame, per_city: int = MAP_SAMPLE_PER_CITY) -> pd.DataFrame:
    """Échantillon stratifié par ville (même effectif par ville → cartes comparables)."""
    parts = [g.sample(n=min(per_city, len(g)), random_state=RANDOM_STATE)
             for _, g in comparables.groupby("city", observed=True)]
    return pd.concat(parts, ignore_index=True)


def predictions_table(preds: pd.DataFrame, best_name: str) -> pd.DataFrame:
    """Réel, prédictions des 4 modèles présentés et résidus du modèle retenu."""
    out = preds[["id", "city", "neighbourhood_cleansed", "room_type", "accommodates",
                 "price"]].copy()
    for name, col in MODEL_COLUMNS.items():
        out[col] = preds[name].astype("float32")
    out["pred_retenu"] = preds[best_name].astype("float32")
    out["residu"] = (out["price"] - out["pred_retenu"]).astype("float32")
    out["erreur_rel"] = (out["residu"].abs() / out["price"]).astype("float32")
    labels = [f"{a}–{b} €" for a, b in zip(PRICE_BANDS[:-1], PRICE_BANDS[1:])]
    out["tranche_prix"] = pd.cut(out["price"], PRICE_BANDS, labels=labels, include_lowest=True)
    return _cat(out, ["city", "neighbourhood_cleansed", "room_type"])


def build_webapp_artifacts(history: pd.DataFrame, model_view: pd.DataFrame,
                           preds: pd.DataFrame, best_name: str,
                           out_dir: Path = WEBAPP_DIR) -> dict[str, Path]:
    """Écrit tous les artefacts de la Web App et renvoie leurs chemins."""
    out_dir.mkdir(parents=True, exist_ok=True)
    obs = observatoire_table(history)
    comp = comparables_table(model_view)
    tables = {
        "annonces_observatoire": obs,
        "evolution_trimestrielle": evolution_table(obs),
        "kpis_villes_quartiers": kpis_table(model_view),
        "echantillon_carte": map_sample(comp),
        "logements_comparables": comp,
        "predictions_test": predictions_table(preds, best_name),
    }
    paths = {}
    for name, df in tables.items():
        path = out_dir / f"{name}.parquet"
        df.to_parquet(path, index=False, compression="zstd")
        paths[name] = path
        log.info("webapp %-26s %8d lignes  %6.2f Mo", name, len(df), path.stat().st_size / 1e6)
    return paths


def main() -> int:
    """Reconstruit les artefacts depuis data/processed et models/ (sans réentraîner)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    meta = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    preds = pd.read_csv(MODELS_DIR / "test_predictions.csv")
    from src.train import split_by_host
    train, validation, _, _ = split_by_host(pd.read_parquet(TRAIN_VIEW_PATH))
    build_webapp_artifacts(pd.read_parquet(HISTORY_PATH), pd.concat([train, validation]),
                           preds, meta["best_model"])
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
