"""Inférence : prix conseillé, fourchette de confiance et facteurs explicatifs."""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

from src.config import METRICS_PATH, PIPELINE_PATH
from src.features import build_inference_frame


@lru_cache(maxsize=1)
def load_model():
    """Charge le pipeline sérialisé (TransformedTargetRegressor ou Pipeline)."""
    return joblib.load(PIPELINE_PATH)


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    """Métadonnées d'entraînement (métriques, niveaux, prix de référence)."""
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def complete_record(record: dict, meta: dict | None = None) -> dict:
    """Complète une saisie partielle avec les médianes de la ville (champs non fournis).

    Les indicateurs d'équipements, la distance au centre et `has_reviews` sont
    recalculés à partir des champs fournis ; seules les autres variables sont complétées.
    """
    meta = meta or load_metadata()
    defaults = dict(meta.get("numeric_defaults", {}).get(record.get("city"), {}))
    derived = {"dist_center_km", "has_reviews"}
    if "amenities" in record:
        derived |= {"amenities_count", *[k for k in defaults if k.startswith("has_")
                                         and k != "has_reviews"]}
    if {"latitude", "longitude"} - set(record):  # position inconnue → médiane ville
        derived.discard("dist_center_km")
    out = {k: v for k, v in defaults.items() if k not in derived}
    out.update({k: v for k, v in record.items() if v is not None})
    return out


def predict_price(record: dict, model=None, meta: dict | None = None) -> dict:
    """Prix conseillé (€/nuit) + fourchette empirique 80 % pour une annonce."""
    model = model or load_model()
    meta = meta or load_metadata()
    X = build_inference_frame(complete_record(record, meta))
    price = float(np.clip(model.predict(X)[0], 0, None))
    lo, hi = meta["interval_ratios"].get(record.get("city"), meta["interval_ratios"]["global"])
    return {"price": price, "low": price * lo, "high": price * hi}


def explain(record: dict, model=None, top: int = 8) -> pd.DataFrame:
    """Contributions locales (valeurs SHAP natives LightGBM) en effet multiplicatif.

    Pour un modèle entraîné sur log(prix), une contribution c ⇒ prix × exp(c).
    """
    model = model or load_model()
    is_log = isinstance(model, TransformedTargetRegressor)
    pipe = model.regressor_ if is_log else model
    prep, est = pipe.named_steps["prep"], pipe.named_steps["model"]
    X = build_inference_frame(complete_record(record))
    Xt = prep.transform(X)
    names = list(prep.get_feature_names_out())
    if hasattr(est, "booster_"):
        contrib = est.booster_.predict(np.asarray(Xt, dtype=float), pred_contrib=True)[0][:-1]
    else:  # repli : pas d'explication locale native
        return pd.DataFrame(columns=["variable", "valeur", "contribution", "effet_pct"])
    df = pd.DataFrame({"variable": names, "valeur": X.iloc[0][names].values,
                       "contribution": contrib})
    df["effet_pct"] = (np.expm1(df["contribution"]) * 100) if is_log else df["contribution"]
    df = df.reindex(df["contribution"].abs().sort_values(ascending=False).index)
    return df.head(top).reset_index(drop=True)
