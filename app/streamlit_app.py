"""Argus IA AirBnB — Estimation & Observatoire des prix sur 4 métropoles françaises.

Lancement : streamlit run app/streamlit_app.py
Les tables lues ici sont de petits Parquet pré-calculés par `python src/train.py`
(dossier data/processed/webapp/) : l'application ne touche jamais aux données brutes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CITIES, FORM_PATH, METRICS_PATH, VIEUX_LYON_EXAMPLE  # noqa: E402
from src.webapp_artifacts import QUARTER_LABELS, WEBAPP_DIR  # noqa: E402

# ---------------------------------------------------------------------------
# Identité visuelle
# ---------------------------------------------------------------------------

CORAL, TEAL, INK, MUTED, LINE, SOFT = (
    "#FF5A5F", "#00A699", "#484848", "#767676", "#EBEBEB", "#F7F7F7")
# Palette catégorielle validée (daltonisme, toutes paires) — une couleur fixe par ville
CITY_COLORS = {"bordeaux": "#3D5A98", "lyon": "#FF5A5F", "paris": "#00A699",
               "pays-basque": "#F2A600"}
PRICE_SCALE = ["#FFB3B5", "#FF5A5F", "#D63F44", "#9E2529", "#5C1114"]  # mono-teinte corail
UP, DOWN = TEAL, CORAL
CITY_ZOOM = {"bordeaux": 10.6, "lyon": 11.2, "paris": 11.4, "pays-basque": 9.4}
ROOM_LABELS = {"Entire home/apt": "Logement entier", "Private room": "Chambre privée",
               "Shared room": "Chambre partagée", "Hotel room": "Chambre d'hôtel"}
AMENITIES_UI = {"has_wifi": "Wifi", "has_kitchen": "Cuisine", "has_washer": "Lave-linge",
                "has_ac": "Climatisation", "has_parking": "Parking", "has_pool": "Piscine",
                "has_elevator": "Ascenseur", "has_workspace": "Bureau"}
FEATURE_LABELS = {
    "city": "Ville", "neighbourhood_cleansed": "Quartier", "room_type": "Type de location",
    "property_type": "Type de bien", "accommodates": "Voyageurs", "bedrooms": "Chambres",
    "beds": "Lits", "bathrooms": "Salles de bain", "bath_shared": "SdB partagée",
    "minimum_nights": "Nuits minimum", "availability_30": "Disponibilité 30 j",
    "availability_90": "Disponibilité 90 j", "availability_365": "Disponibilité 365 j",
    "number_of_reviews": "Nombre d'avis", "number_of_reviews_ltm": "Avis sur 12 mois",
    "reviews_per_month": "Avis par mois", "has_reviews": "A des avis",
    "review_scores_rating": "Note globale", "review_scores_accuracy": "Note exactitude",
    "review_scores_cleanliness": "Note propreté", "review_scores_checkin": "Note arrivée",
    "review_scores_communication": "Note communication",
    "review_scores_location": "Note emplacement", "review_scores_value": "Note qualité-prix",
    "host_is_superhost": "Superhost", "host_listings_count": "Annonces de l'hôte",
    "instant_bookable": "Réservation instantanée", "latitude": "Latitude",
    "maximum_nights": "Durée maximale du séjour", "availability_60": "Disponibilité à 60 jours",
    "host_total_listings_count": "Total des annonces de l’hôte",
    "days_31_90": "Disponibilité des jours 31 à 90", "days_91_365": "Disponibilité après 90 jours",
    "recent_share": "Part d’avis récents", "beds_per_guest": "Lits par voyageur",
    "reviews_age": "Ancienneté estimée des avis",
    "longitude": "Longitude", "dist_center_km": "Distance au centre",
    "amenities_count": "Nombre d'équipements", **AMENITIES_UI,
}
MODELS_SHOWN = {
    "pred_simple": "Régression simple",
    "pred_multiple_v1": "Régression multiple v1 (cours)",
    "pred_multiple_v2": "Régression multiple v2 (complète)",
    "pred_retenu": "Modèle retenu",
}
MODEL_NAME_TO_COL = {
    "Régression linéaire simple (accommodates)": "pred_simple",
    "Régression multiple v1 (baseline cours)": "pred_multiple_v1",
    "Régression multiple v2 (toutes variables)": "pred_multiple_v2",
}
PRICED_QUARTERS = ["2026Q1", "2026Q2", "2026Q3"]

SCENARIOS: dict[str, dict] = {
    "Cas du cours — Cœur Vieux Lyon": {
        "desc": "Appartement entier · 4 pers. · 2 ch. · 2 lits · 1 SdB · note 4,79 · 58 avis",
        "city": "lyon", "hood": VIEUX_LYON_EXAMPLE["neighbourhood_cleansed"],
        "room": "Entire home/apt", "ptype": "Entire rental unit", "acc": 4, "bedrooms": 2,
        "beds": 2, "baths": 1.0, "rating": 4.79, "reviews": 58, "minn": 2, "superhost": False,
        "instant": True, "shared": False, "amen": ["has_wifi", "has_kitchen", "has_washer"],
        "amen_count": 30, "lat": VIEUX_LYON_EXAMPLE["latitude"],
        "lon": VIEUX_LYON_EXAMPLE["longitude"]},
    "Paris — Studio Marais": {
        "desc": "Studio · 2 pers. · 1 ch. · 1 lit · Superhost · note 4,92 · 140 avis",
        "city": "paris", "hood": "Temple", "room": "Entire home/apt",
        "ptype": "Entire rental unit", "acc": 2, "bedrooms": 1, "beds": 1, "baths": 1.0,
        "rating": 4.92, "reviews": 140, "minn": 2, "superhost": True, "instant": True,
        "shared": False, "amen": ["has_wifi", "has_kitchen", "has_washer", "has_workspace"],
        "amen_count": 35, "lat": 48.8610, "lon": 2.3600},
    "Bordeaux — Échoppe Chartrons": {
        "desc": "Maison · 6 pers. · 3 ch. · 4 lits · 2 SdB · note 4,85 · 35 avis",
        "city": "bordeaux", "hood": "Chartrons - Grand Parc - Jardin Public",
        "room": "Entire home/apt", "ptype": "Entire townhouse", "acc": 6, "bedrooms": 3,
        "beds": 4, "baths": 2.0, "rating": 4.85, "reviews": 35, "minn": 2, "superhost": False,
        "instant": True, "shared": False,
        "amen": ["has_wifi", "has_kitchen", "has_washer", "has_workspace"],
        "amen_count": 40, "lat": 44.8560, "lon": -0.5720},
    "Pays Basque — Villa Biarritz Côte des Basques": {
        "desc": "Villa · 8 pers. · 4 ch. · 5 lits · 3 SdB · piscine · note 4,9 · 22 avis",
        "city": "pays-basque", "hood": "Biarritz", "room": "Entire home/apt",
        "ptype": "Entire villa", "acc": 8, "bedrooms": 4, "beds": 5, "baths": 3.0,
        "rating": 4.9, "reviews": 22, "minn": 3, "superhost": True, "instant": False,
        "shared": False,
        "amen": ["has_wifi", "has_kitchen", "has_washer", "has_parking", "has_pool", "has_ac"],
        "amen_count": 55, "lat": 43.4785, "lon": -1.5655},
}

st.set_page_config(page_title="Argus IA AirBnB — Estimation & Observatoire des prix",
                   page_icon="🏠", layout="wide", initial_sidebar_state="expanded")

st.markdown(f"""
<style>
.block-container {{padding-top: 3.2rem; padding-bottom: 2rem; max-width: 1480px;}}
h1, h2, h3, h4, h5 {{color: {INK};}}
.banner {{background: {INK}; border-radius: 18px; padding: 22px 28px; margin-bottom: 10px;
          display: flex; justify-content: space-between; align-items: center; gap: 24px;
          flex-wrap: wrap;}}
.banner h1 {{color: #FFFFFF; font-size: 1.7rem; margin: 0; padding: 0; line-height: 1.25;}}
.banner .sub {{color: #DDDDDD; font-size: .95rem; margin-top: 6px;}}
.banner .sub b {{color: #FFFFFF;}}
.chips {{display: flex; gap: 10px; flex-wrap: wrap;}}
.chip {{background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.18);
        border-radius: 12px; padding: 8px 14px; color: #FFFFFF; text-align: center;}}
.chip b {{display: block; font-size: 1.25rem; color: #FFFFFF;}}
.chip span {{font-size: .75rem; color: #DDDDDD;}}
.kpi {{border: 1px solid {LINE}; border-radius: 14px; padding: 14px 16px; background: #FFFFFF;
       box-shadow: 0 1px 2px rgba(0,0,0,.04), 0 6px 16px rgba(0,0,0,.04); height: 100%;}}
.kpi .lab {{color: {MUTED}; font-size: .82rem;}}
.kpi .val {{color: {INK}; font-size: 1.5rem; font-weight: 700; line-height: 1.25;}}
.kpi .delta {{font-size: .82rem; color: {MUTED}; line-height: 1.6;}}
.kpi .delta b {{color: {INK};}}
.kpi .dot {{display: inline-block; width: 10px; height: 10px; border-radius: 50%;
            margin-right: 6px;}}
.price-card {{border: 1px solid {LINE}; border-radius: 18px; padding: 20px 24px;
              background: #FFFFFF; box-shadow: 0 2px 4px rgba(0,0,0,.04),
              0 10px 24px rgba(0,0,0,.06);}}
.price-card .lab {{color: {MUTED}; font-size: .9rem;}}
.price-card .big {{color: {INK}; font-size: 3rem; font-weight: 800; line-height: 1.1;}}
.price-card .range {{color: {INK}; font-size: 1rem; margin-top: 4px;}}
.badge {{display: inline-block; border-radius: 999px; padding: 3px 12px; font-size: .78rem;
         font-weight: 600; margin-top: 10px;}}
.badge.high {{background: #E6F6F5; color: #00756C;}}
.badge.mid {{background: #FFF4DB; color: #8A5A00;}}
.badge.low {{background: #FFE9EA; color: #B0262B;}}
.insight {{border-radius: 12px; background: {SOFT}; padding: 12px 16px; color: {INK};
           font-size: .92rem; border: 1px solid {LINE};}}
.step {{border: 1px solid {LINE}; border-radius: 14px; padding: 14px; background: #FFFFFF;
        height: 100%;}}
.step .num {{display: inline-flex; width: 28px; height: 28px; border-radius: 50%;
             background: {CORAL}; color: #FFFFFF; font-weight: 700; align-items: center;
             justify-content: center;}}
.step b {{color: {INK};}}
.step p {{color: {MUTED}; font-size: .82rem; margin: 4px 0 0;}}
.arrow {{color: {CORAL}; font-size: 1.8rem; text-align: center; padding-top: 34px;}}
</style>""", unsafe_allow_html=True)

pio.templates["argus"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, 'Segoe UI', Roboto, sans-serif", color=INK, size=13),
    colorway=list(CITY_COLORS.values()), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
    separators=", ", hoverlabel=dict(bgcolor="#FFFFFF", font_color=INK, bordercolor=LINE),
    xaxis=dict(gridcolor=LINE, zeroline=False, linecolor=LINE),
    yaxis=dict(gridcolor=LINE, zeroline=False, linecolor=LINE),
    title=dict(font=dict(size=15, color=INK), x=0, xanchor="left"),
    legend=dict(orientation="h", y=-0.2, title=None),
    margin=dict(l=10, r=10, t=48, b=10)))
pio.templates.default = "plotly_white+argus"
PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

# ---------------------------------------------------------------------------
# Formatage français
# ---------------------------------------------------------------------------


def fr(x: float, dec: int = 0) -> str:
    """1234.5 → '1 234,5' (espace insécable, virgule décimale)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:,.{dec}f}".replace(",", " ").replace(".", ",")


def eur(x: float, dec: int = 0) -> str:
    return f"{fr(x, dec)} €"


def pct(x: float, dec: int = 0, sign: bool = False) -> str:
    s = f"{x:+.{dec}f}" if sign else f"{x:.{dec}f}"
    return s.replace(".", ",").replace("-", "−") + " %"


def kpi(label: str, value: str, delta: str = "", color: str | None = None) -> str:
    dot = f"<span class='dot' style='background:{color}'></span>" if color else ""
    return (f"<div class='kpi'><div class='lab'>{dot}{label}</div><div class='val'>{value}</div>"
            f"<div class='delta'>{delta}</div></div>")


def show(fig: go.Figure, height: int = 380) -> None:
    fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)

# ---------------------------------------------------------------------------
# Chargement (mis en cache)
# ---------------------------------------------------------------------------


ARTIFACTS = ["annonces_observatoire", "evolution_trimestrielle", "kpis_villes_quartiers",
             "echantillon_carte", "logements_comparables", "predictions_test"]


@st.cache_data(show_spinner=False)
def load_table(name: str) -> pd.DataFrame:
    return pd.read_parquet(WEBAPP_DIR / f"{name}.parquet")


@st.cache_data(show_spinner=False)
def load_meta() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Chargement du modèle…")
def load_pipeline():
    import joblib
    return joblib.load(FORM_PATH)


def _secrets() -> dict:
    """Secrets Streamlit éventuels (absents en local : dictionnaire vide)."""
    try:
        return dict(st.secrets)
    except Exception:  # aucun fichier secrets.toml
        return {}


def ensure_artifacts() -> bool:
    """Vérifie les artefacts ; sinon les télécharge (Release) ou les reconstruit en local."""
    from src.config import HISTORY_PATH
    from src.runtime_assets import ensure_runtime, missing_files
    # Déploiement cloud : pas de données brutes ni traitées, on récupère l'archive Release.
    if not FORM_PATH.exists() or (missing_files() and not HISTORY_PATH.exists()):
        try:
            with st.spinner("Premier démarrage : téléchargement du modèle et des tables "
                            "(≈ 70 Mo)…"):
                ensure_runtime(_secrets())
            st.cache_data.clear()
        except Exception as exc:  # réseau, URL ou archive invalide
            st.error(f"Téléchargement des artefacts impossible : {exc}")
    if not (FORM_PATH.exists() and METRICS_PATH.exists()):
        st.error("Modèle absent. Lancez la collecte puis l'entraînement :")
        st.code("python src/data/collect_insideairbnb.py\npython src/train.py --rebuild")
        return False
    missing = [n for n in ARTIFACTS if not (WEBAPP_DIR / f"{n}.parquet").exists()]
    if missing:
        from src.config import HISTORY_PATH, TRAIN_VIEW_PATH
        if not (HISTORY_PATH.exists() and TRAIN_VIEW_PATH.exists()):
            st.error("Données traitées introuvables. Lancez :")
            st.code("python src/train.py --rebuild")
            return False
        with st.spinner("Première exécution : préparation des tables légères (≈ 5 s)…"):
            from src.webapp_artifacts import main as build_artifacts
            build_artifacts()
        st.cache_data.clear()
    return True

# ---------------------------------------------------------------------------
# Barre latérale : scénarios + filtres globaux
# ---------------------------------------------------------------------------


def city_row(city: str) -> pd.Series:
    k = load_table("kpis_villes_quartiers")
    return k[(k.niveau == "ville") & (k.city == city)].iloc[0]


def hood_centroid(city: str, hood: str) -> tuple[float, float]:
    k = load_table("kpis_villes_quartiers")
    row = k[(k.niveau == "quartier") & (k.city == city) & (k.neighbourhood == hood)]
    row = row.iloc[0] if len(row) else city_row(city)
    return float(row.latitude), float(row.longitude)


def apply_scenario() -> None:
    sc, ss = SCENARIOS[st.session_state["scenario"]], st.session_state
    ss.f_city, ss.f_hood, ss.f_room, ss.f_ptype = sc["city"], sc["hood"], sc["room"], sc["ptype"]
    ss.f_acc, ss.f_bedrooms, ss.f_beds = sc["acc"], sc["bedrooms"], sc["beds"]
    ss.f_baths, ss.f_rating, ss.f_reviews, ss.f_minn = (
        sc["baths"], sc["rating"], sc["reviews"], sc["minn"])
    ss.f_superhost, ss.f_instant, ss.f_shared = sc["superhost"], sc["instant"], sc["shared"]
    for k in AMENITIES_UI:
        ss[f"f_{k}"] = k in sc["amen"]
    ss.f_amen_count, ss.f_lat, ss.f_lon = sc["amen_count"], sc["lat"], sc["lon"]


def on_city_change() -> None:
    city = st.session_state.f_city
    hoods = load_meta()["neighbourhoods"][city]
    mode = city_row(city).neighbourhood_mode
    st.session_state.f_hood = mode if mode in hoods else hoods[0]
    on_hood_change()


def on_hood_change() -> None:
    st.session_state.f_lat, st.session_state.f_lon = hood_centroid(
        st.session_state.f_city, st.session_state.f_hood)


def sidebar() -> dict:
    if "scenario" not in st.session_state:
        st.session_state.scenario = next(iter(SCENARIOS))
        apply_scenario()
    # Les onglets étant paresseux, les widgets du simulateur ne sont pas rendus quand un autre
    # onglet est ouvert : on réaffecte leurs clés pour empêcher Streamlit de les nettoyer.
    for key in [k for k in st.session_state.keys() if str(k).startswith("f_")]:
        st.session_state[key] = st.session_state[key]
    with st.sidebar:
        st.markdown("### 🎯 Scénarios en 1 clic")
        st.radio("Scénario du simulateur", list(SCENARIOS), key="scenario",
                 on_change=apply_scenario, label_visibility="collapsed")
        st.caption(SCENARIOS[st.session_state.scenario]["desc"])
        st.button("↺ Réinitialiser le scénario", on_click=apply_scenario, key="reset_scenario",
                  width="stretch")
        st.divider()
        st.markdown("### 🔎 Filtres")
        cities = st.multiselect("Villes", list(CITIES), default=list(CITIES),
                                format_func=CITIES.get, key="flt_cities")
        rooms = st.multiselect("Type de logement", list(ROOM_LABELS), default=list(ROOM_LABELS),
                               format_func=ROOM_LABELS.get, key="flt_rooms")
        price = st.slider("Gamme de prix (€ / nuit)", 15, 1000, (15, 1000), step=5,
                          key="flt_price")
        superhost = st.radio("Statut de l'hôte", ["Tous", "Superhosts", "Autres hôtes"],
                             horizontal=True, key="flt_superhost")
        quarter = st.selectbox("Trimestre (observatoire)", PRICED_QUARTERS[::-1],
                               format_func=QUARTER_LABELS.get, key="flt_quarter")
        st.caption("Filtres appliqués aux onglets Observatoire, Dynamique et Laboratoire ; "
                   "le trimestre ne concerne que l'Observatoire.")
        st.divider()
        st.caption("Projet de **Joud Atallah & Walid Hdilou** · données "
                   "[Inside Airbnb](https://insideairbnb.com/) (CC BY 4.0)")
    return {"cities": cities, "rooms": rooms, "price": tuple(price), "superhost": superhost,
            "quarter": quarter}


def filters_are_default(rooms: tuple, price: tuple, superhost: str) -> bool:
    return set(rooms) == set(ROOM_LABELS) and tuple(price) == (15, 1000) and superhost == "Tous"


@st.cache_data(show_spinner=False, max_entries=64)
def filtered_obs(cities: tuple, rooms: tuple, price: tuple, superhost: str,
                 quarter: str | None, priced_only: bool = True) -> pd.DataFrame:
    """Annonces filtrées (arguments en tuples → clé de cache hachable)."""
    d = load_table("annonces_observatoire")
    m = d.city.isin(cities) & d.room_type.isin(rooms)
    if quarter:
        m &= d.quarter == quarter
    if superhost == "Superhosts":
        m &= d.superhost == 1
    elif superhost == "Autres hôtes":
        m &= d.superhost == 0
    if priced_only:
        m &= d.price.between(*price)
    return d[m]


def header(meta: dict) -> None:
    evo = load_table("evolution_trimestrielle")
    st.markdown(f"""
<div class="banner">
  <div>
    <h1>🏠 Argus IA AirBnB — Estimation &amp; Observatoire des Prix sur 4 Métropoles Françaises</h1>
    <div class="sub">Bordeaux · Lyon · Paris · Pays Basque — données Inside Airbnb,
    déc. 2025 → sept. 2026 · Projet de <b>Joud Atallah &amp; Walid Hdilou</b></div>
  </div>
  <div class="chips">
    <div class="chip"><b>{fr(evo.annonces.sum())}</b><span>annonces</span></div>
    <div class="chip"><b>4</b><span>villes</span></div>
    <div class="chip"><b>4</b><span>trimestres</span></div>
    <div class="chip"><b>{fr(meta['n_listings'])}</b><span>logements modélisés</span></div>
  </div>
</div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Onglet 1 — Simulateur
# ---------------------------------------------------------------------------


def comparables(record: dict, n: int = 5) -> pd.DataFrame:
    """Plus proches voisins réels : même ville et type ; même quartier si l'offre suffit."""
    c = load_table("logements_comparables")
    cand = c[(c.city == record["city"]) & (c.room_type == record["room_type"])]
    same_hood = cand[cand.neighbourhood_cleansed == record["neighbourhood_cleansed"]]
    if len(same_hood) >= 15:
        cand = same_hood
    lat, lon = np.radians(record["latitude"]), np.radians(record["longitude"])
    clat = np.radians(cand.latitude.to_numpy(float))
    clon = np.radians(cand.longitude.to_numpy(float))
    a = np.sin((clat - lat) / 2) ** 2 + np.cos(lat) * np.cos(clat) * np.sin((clon - lon) / 2) ** 2
    km = 2 * 6371.0088 * np.arcsin(np.sqrt(a))
    score = (np.abs(cand.accommodates.to_numpy() - record["accommodates"]) / 2
             + np.abs(cand.bedrooms.to_numpy() - record["bedrooms"])
             + np.abs(cand.bathrooms.to_numpy() - record["bathrooms"]) / 2 + km / 1.5)
    idx = np.argsort(score)[:n]
    return cand.iloc[idx].assign(distance_km=km[idx])


def confidence(record: dict) -> tuple[str, str, int]:
    """Badge de confiance : densité d'offres comparables dans les données d'entraînement."""
    c = load_table("logements_comparables")
    n = int(((c.city == record["city"]) & (c.room_type == record["room_type"])
             & (c.neighbourhood_cleansed == record["neighbourhood_cleansed"])).sum())
    unusual = record["accommodates"] > 10 or record["bedrooms"] > 5
    if n >= 200 and not unusual:
        return "high", "Nombreux comparables", n
    if n >= 40:
        return "mid", "Quelques comparables", n
    return "low", "Peu de comparables", n


def city_reference(city: str) -> dict:
    """Logement type de la ville : modalités les plus fréquentes + médianes."""
    v = city_row(city)
    return {"city": city, "neighbourhood_cleansed": v.neighbourhood_mode,
            "room_type": v.room_type_mode, "property_type": v.property_type_mode,
            "latitude": float(v.latitude), "longitude": float(v.longitude)}


def simulator_form(meta: dict) -> dict:
    ss = st.session_state
    with st.container(border=True):
        st.markdown("**📍 Localisation**")
        c1, c2 = st.columns(2)
        c1.selectbox("Ville", list(CITIES), format_func=CITIES.get, key="f_city",
                     on_change=on_city_change)
        hoods = meta["neighbourhoods"][ss.f_city]
        if ss.f_hood not in hoods:
            ss.f_hood = hoods[0]
        c2.selectbox("Quartier", hoods, key="f_hood", on_change=on_hood_change)
    with st.container(border=True):
        st.markdown("**🏠 Capacité & pièces**")
        c1, c2 = st.columns(2)
        rooms = [r for r in ROOM_LABELS if r in meta["category_levels"]["room_type"]]
        c1.selectbox("Type de location", rooms, format_func=ROOM_LABELS.get, key="f_room")
        ptypes = list(meta["property_types_by_room"].get(ss.f_room, []))
        if ss.f_ptype not in ptypes:
            if ss.f_ptype in meta["category_levels"]["property_type"]:
                ptypes.insert(0, ss.f_ptype)
            else:
                ss.f_ptype = ptypes[0]
        c2.selectbox("Type de bien", ptypes, key="f_ptype")
        c1, c2, c3, c4 = st.columns(4)
        c1.number_input("Voyageurs", 1, 16, key="f_acc")
        c2.number_input("Chambres", 0, 10, key="f_bedrooms")
        c3.number_input("Lits", 0, 20, key="f_beds")
        c4.number_input("Salles de bain", 0.0, 8.0, step=0.5, format="%.1f", key="f_baths")
    with st.container(border=True):
        st.markdown("**✨ Équipements clés**")
        cols = st.columns(4)
        for i, (k, lab) in enumerate(AMENITIES_UI.items()):
            cols[i % 4].checkbox(lab, key=f"f_{k}")
        st.slider("Nombre total d'équipements déclarés", 5, 100, key="f_amen_count")
    with st.container(border=True):
        st.markdown("**⭐ Réputation & hôte**")
        c1, c2, c3 = st.columns(3)
        c1.slider("Note moyenne", 1.0, 5.0, step=0.01, key="f_rating")
        c2.number_input("Nombre d'avis", 0, 3000, key="f_reviews")
        c3.number_input("Nuits minimum", 1, 30, key="f_minn")
        c1, c2, c3 = st.columns(3)
        c1.toggle("Superhost", key="f_superhost")
        c2.toggle("Réservation instantanée", key="f_instant")
        c3.toggle("SdB partagée", key="f_shared")
        with st.expander("Position précise (optionnel)"):
            c1, c2 = st.columns(2)
            c1.number_input("Latitude", format="%.4f", key="f_lat")
            c2.number_input("Longitude", format="%.4f", key="f_lon")
    return {"city": ss.f_city, "neighbourhood_cleansed": ss.f_hood, "room_type": ss.f_room,
            "property_type": ss.f_ptype, "accommodates": int(ss.f_acc),
            "bedrooms": int(ss.f_bedrooms), "beds": int(ss.f_beds),
            "bathrooms": float(ss.f_baths), "bath_shared": int(ss.f_shared),
            "review_scores_rating": float(ss.f_rating), "number_of_reviews": int(ss.f_reviews),
            "reviews_per_month": None if ss.f_reviews else 0.0,
            "minimum_nights": int(ss.f_minn), "host_is_superhost": int(ss.f_superhost),
            "instant_bookable": int(ss.f_instant), "amenities_count": int(ss.f_amen_count),
            "latitude": float(ss.f_lat), "longitude": float(ss.f_lon),
            **{k: int(ss[f"f_{k}"]) for k in AMENITIES_UI}}


def bullet_chart(pred: dict, crow: pd.Series, hood_ref: float | None, comp_ref: float) -> None:
    """Jauge : 50 % central de la ville, fourchette 80 %, repères et prix conseillé."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[crow.prix_q3 - crow.prix_q1], base=[crow.prix_q1], y=["prix"],
                         orientation="h", marker_color="#EDEDED", width=0.7,
                         name="Ville : 50 % central", hoverinfo="skip"))
    fig.add_trace(go.Bar(x=[pred["high"] - pred["low"]], base=[pred["low"]], y=["prix"],
                         orientation="h", marker_color="#FFC9CB", width=0.32,
                         name="Fourchette 80 %", hoverinfo="skip"))
    for val, name, sym, color, size in [
            (float(crow.prix_median), "Médiane ville", "line-ns", INK, 22),
            (hood_ref, "Médiane quartier", "diamond", INK, 13),
            (comp_ref, "Médiane comparables", "square", MUTED, 12),
            (pred["price"], "Prix conseillé", "circle", CORAL, 19)]:
        if val:
            fig.add_trace(go.Scatter(
                x=[val], y=["prix"], mode="markers", name=name,
                marker=dict(symbol=sym, size=size, color=color,
                            line=dict(color=INK if sym == "line-ns" else "#FFFFFF", width=2)),
                hovertemplate=f"{name} : %{{x:.0f}} €<extra></extra>"))
    fig.update_layout(barmode="overlay", legend=dict(orientation="h", y=-0.5, x=0),
                      margin=dict(l=10, r=10, t=40, b=10),
                      title="Position du logement sur son marché")
    fig.update_yaxes(showticklabels=False, showgrid=False)
    fig.update_xaxes(ticksuffix=" €")
    show(fig, 240)


def waterfall(record: dict, model, meta: dict, pred_price: float) -> None:
    from src.predict import explain_vs_reference

    ref = city_reference(record["city"])
    try:
        wf = explain_vs_reference(record, ref, model=model, meta=meta)
    except TypeError:
        st.info("Décomposition disponible pour les modèles compatibles.")
        return
    ref_label = (f"Logement type<br>{CITIES[record['city']]}")
    labels = [g.replace(" (quartier, distance)", "").replace(" & ", " &<br>") for g in wf.groupe]
    fig = go.Figure(go.Waterfall(
        orientation="v", measure=["absolute", *["relative"] * len(wf), "total"],
        x=[ref_label, *labels, "<b>Prix conseillé</b>"],
        y=[wf.attrs["prix_reference"], *wf["delta_eur"], 0],
        text=[eur(wf.attrs["prix_reference"]),
              *[("±0 €" if abs(d) < 0.5 else f"{'+' if d > 0 else '−'}{fr(abs(d))} €")
              for d in wf["delta_eur"]],
              eur(wf.attrs["prix_final"])],
        textposition="outside", connector=dict(line=dict(color=LINE, width=1)),
        increasing=dict(marker=dict(color=UP)), decreasing=dict(marker=dict(color=DOWN)),
        totals=dict(marker=dict(color=INK)), cliponaxis=False,
        hovertemplate="%{x}<br>%{text}<extra></extra>"))
    top_val = max(wf[["prix_avant", "prix_apres"]].max().max(), pred_price)
    fig.update_yaxes(ticksuffix=" €", range=[0, top_val * 1.2])
    fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
    show(fig, 400)
    top = wf.loc[wf["delta_eur"].abs().idxmax()]
    st.markdown(
        f"<div class='insight'>Point de départ : le logement le plus courant à "
        f"{CITIES[record['city']]} ({ROOM_LABELS.get(ref['room_type'], ref['room_type']).lower()}"
        f", {ref['neighbourhood_cleansed']}, caractéristiques médianes) est estimé à "
        f"<b>{eur(wf.attrs['prix_reference'])}</b>. Plus grand écart observé : "
        f"<b>{top.groupe.lower()}</b> ({'+' if top.delta_eur >= 0 else '−'}"
        f"{eur(abs(top.delta_eur))}). On remplace les caractéristiques "
        "du logement type groupe par groupe. "
        "Les écarts dépendent de cet ordre et ne prouvent pas un lien de cause à effet.</div>",
        unsafe_allow_html=True)


def tab_simulator(meta: dict) -> None:
    from src.predict import predict_price

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        record = simulator_form(meta)
    model = load_pipeline()
    pred = predict_price(record, model=model, meta=meta)
    crow = city_row(record["city"])
    hood_ref = meta["reference_prices"]["neighbourhood"].get(
        f"{record['city']}|{record['neighbourhood_cleansed']}")
    comp = load_table("logements_comparables")
    same = comp[(comp.city == record["city"]) & (comp.room_type == record["room_type"])
                & (comp.accommodates == record["accommodates"])]
    comp_ref = float(same.price.median()) if len(same) >= 20 else float(crow.prix_median)
    level, label, n_conf = confidence(record)

    with right:
        st.markdown(f"""
<div class="price-card">
  <div class="lab">Prix conseillé par nuit · {CITIES[record['city']]},
  {record['neighbourhood_cleansed']}</div>
  <div class="big">{eur(pred['price'], 1)}</div>
  <div class="range">Fourchette indicative (objectif 80 %)
  <b>{eur(pred['low'])} – {eur(pred['high'])}</b></div>
  <span class="badge {level}">{label} · {fr(n_conf)} annonces de ce type dans le quartier</span>
</div>""", unsafe_allow_html=True)
        st.write("")
        refs = [("Médiane du quartier", hood_ref),
                (f"Comparables · {record['accommodates']} voyageurs", comp_ref),
                (f"Médiane {CITIES[record['city']]}", float(crow.prix_median))]
        for col, (lab, val) in zip(st.columns(3), refs):
            delta = (f"conseillé {pct((pred['price'] / val - 1) * 100, 0, sign=True)}"
                     if val else "")
            col.markdown(kpi(lab, eur(val, 1) if val else "—", delta), unsafe_allow_html=True)
        bullet_chart(pred, crow, hood_ref, comp_ref)

    st.markdown("#### Pourquoi ce prix ? Du logement type de la ville au vôtre")
    waterfall(record, model, meta, pred["price"])

    st.markdown("#### 5 logements similaires à proximité")
    near = comparables(record)
    st.dataframe(pd.DataFrame({
        "Quartier": near.neighbourhood_cleansed.astype(str),
        "Type": near.property_type.astype(str),
        "Voyageurs": near.accommodates.astype(int), "Chambres": near.bedrooms.astype(int),
        "SdB": [fr(v, 1) for v in near.bathrooms],
        "Note": [f"{fr(v, 2)} ★" if pd.notna(v) else "—" for v in near.review_scores_rating],
        "Avis": near.number_of_reviews.astype(int),
        "Distance": [f"{fr(v, 2)} km" for v in near.distance_km],
        "Prix affiché": [eur(v) for v in near.price],
        "Annonce": "https://www.airbnb.fr/rooms/" + near.id.astype(str)}),
        hide_index=True, width="stretch", column_config={
            "Annonce": st.column_config.LinkColumn(display_text="voir")})
    st.caption(f"Médiane des 5 comparables : {eur(near.price.median())} · plus proches voisins "
               "sur la capacité, les chambres, les salles de bain et la distance (Haversine), "
               "parmi les logements du même type et, quand l'offre le permet, du même quartier.")

# ---------------------------------------------------------------------------
# Onglet 2 — Observatoire
# ---------------------------------------------------------------------------


def tukey_box(fig: go.Figure, prices: pd.Series, name: str, color: str,
              horizontal: bool = False) -> None:
    """Boîte pré-calculée (moustaches de Tukey) : léger quel que soit le volume."""
    if prices.empty:
        return
    q1, med, q3 = prices.quantile([.25, .5, .75])
    lo, hi = max(prices.min(), q1 - 1.5 * (q3 - q1)), min(prices.max(), q3 + 1.5 * (q3 - q1))
    pos = {"y": [name]} if horizontal else {"x": [name]}
    fig.add_trace(go.Box(name=name, q1=[q1], median=[med], q3=[q3], lowerfence=[lo],
                         upperfence=[hi], marker_color=color, fillcolor=color, opacity=0.85,
                         line=dict(color=INK, width=1), boxpoints=False,
                         orientation="h" if horizontal else "v", **pos))


def tab_observatory(f: dict) -> None:
    d = filtered_obs(tuple(f["cities"]), tuple(f["rooms"]), f["price"], f["superhost"],
                     f["quarter"])
    if d.empty:
        st.warning("Aucune annonce ne correspond aux filtres : élargissez la sélection dans "
                   "la barre latérale.")
        return
    st.markdown(f"##### Indicateurs — {QUARTER_LABELS[f['quarter']]} · "
                f"{fr(len(d))} annonces réservables")
    all_med = d.price.median()
    for col, city in zip(st.columns(len(f["cities"])), f["cities"]):
        x = d[d.city == city]
        with col:
            if x.empty:
                st.markdown(kpi(CITIES[city], "—", "aucune annonce", CITY_COLORS[city]),
                            unsafe_allow_html=True)
                continue
            med = x.price.median()
            st.markdown(kpi(
                f"{CITIES[city]} · prix médian", eur(med, 1),
                f"{pct((med / all_med - 1) * 100, 0, True)} vs ensemble<br>"
                f"Prix moyen <b>{eur(x.price.mean(), 1)}</b><br>"
                f"Logements entiers <b>{pct((x.room_type == 'Entire home/apt').mean() * 100)}"
                f"</b><br>Superhosts <b>{pct(x.superhost.mean() * 100)}</b><br>"
                f"Note moyenne <b>{fr(x.rating.mean(), 2)} ★</b> · "
                f"<b>{fr(len(x))}</b> annonces", CITY_COLORS[city]), unsafe_allow_html=True)

    st.write("")
    zoom_city = st.selectbox("Zoom sur", f["cities"], format_func=CITIES.get, key="map_city")
    c1, c2 = st.columns([1.35, 1], gap="large")
    with c1:
        m = load_table("echantillon_carte")
        m = m[(m.city == zoom_city) & m.room_type.isin(f["rooms"]) & m.price.between(*f["price"])]
        if f["superhost"] != "Tous":
            m = m[m.host_is_superhost == (1 if f["superhost"] == "Superhosts" else 0)]
        if m.empty:
            st.warning("Aucun logement à afficher sur la carte avec ces filtres.")
        else:
            lo, hi = m.price.quantile([.05, .95])
            fig = go.Figure(go.Scattermap(
                lat=m.latitude, lon=m.longitude, mode="markers",
                marker=dict(size=7, color=m.price, colorscale=PRICE_SCALE, cmin=lo, cmax=hi,
                            opacity=0.8, colorbar=dict(title="€ / nuit", thickness=12)),
                customdata=np.stack([m.neighbourhood_cleansed.astype(str),
                                     m.property_type.astype(str), m.accommodates,
                                     m.price.round(0), m.review_scores_rating.round(2)], axis=1),
                hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} · "
                              "%{customdata[2]} voyageurs<br>%{customdata[3]} € / nuit · "
                              "note %{customdata[4]}<extra></extra>"))
            fig.update_layout(map=dict(style="carto-positron", zoom=CITY_ZOOM[zoom_city],
                                       center=dict(lat=float(m.latitude.median()),
                                                   lon=float(m.longitude.median()))),
                              margin=dict(l=0, r=0, t=40, b=0),
                              title=f"{CITIES[zoom_city]} — {fr(len(m))} logements "
                                    "(échantillon stratifié de la vue modèle)")
            show(fig, 560)
    with c2:
        fig = go.Figure()
        for city in f["cities"]:
            tukey_box(fig, d.loc[d.city == city, "price"], CITIES[city], CITY_COLORS[city])
        fig.update_layout(title="Distribution des prix par ville", showlegend=False)
        fig.update_yaxes(ticksuffix=" €")
        show(fig, 260)
        x = d[d.city == zoom_city]
        fig = go.Figure()
        for t in x.property_type.value_counts().head(7).index[::-1]:
            p = x.loc[x.property_type == t, "price"]
            tukey_box(fig, p, f"{t} ({fr(len(p))})", CITY_COLORS[zoom_city], horizontal=True)
        fig.update_layout(title=f"Par type de bien — {CITIES[zoom_city]}", showlegend=False)
        fig.update_xaxes(ticksuffix=" €")
        show(fig, 300)

    q = (d[d.city == zoom_city].groupby("neighbourhood", observed=True)["price"]
         .agg(["median", "size"]).query("size >= 20").sort_values("median"))
    if len(q) >= 2:
        for col, sub, title, color in zip(
                st.columns(2), [q.tail(10), q.head(10).iloc[::-1]],
                ["Top 10 des quartiers les plus chers", "Top 10 des quartiers les plus abordables"],
                [CORAL, TEAL]):
            fig = go.Figure(go.Bar(
                x=sub["median"], y=sub.index.astype(str), orientation="h", marker_color=color,
                text=[eur(v) for v in sub["median"]], textposition="outside", cliponaxis=False,
                customdata=sub["size"],
                hovertemplate="%{y}<br>médiane %{x:.0f} € · %{customdata} annonces"
                              "<extra></extra>"))
            fig.update_xaxes(range=[0, q["median"].max() * 1.2], ticksuffix=" €")
            fig.update_layout(title=f"{title} — {CITIES[zoom_city]}")
            with col:
                show(fig, 380)
        st.caption("Quartiers comptant au moins 20 annonces avec les filtres actifs.")
    else:
        st.info("Pas assez d'annonces par quartier pour établir un classement avec ces filtres.")

# ---------------------------------------------------------------------------
# Onglet 3 — Dynamique temporelle
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False, max_entries=32)
def evolution(cities: tuple, rooms: tuple, price: tuple, superhost: str) -> pd.DataFrame:
    """Chemin rapide : table pré-calculée ; sinon recalcul exact sur les annonces filtrées."""
    if filters_are_default(rooms, price, superhost):
        e = load_table("evolution_trimestrielle")
        return e[e.city.isin(cities)].copy()
    d = filtered_obs(cities, rooms, price, superhost, None, priced_only=False)
    d = d.assign(reservable=d.price.notna().astype(float), in_range=d.price.between(*price))
    vol = d.groupby(["city", "quarter"], observed=True).agg(
        annonces=("price", "size"), pct_reservables=("reservable", "mean"),
        pct_dispo_30=("dispo_30", "mean")).reset_index()
    prices = d[d.in_range].groupby(["city", "quarter"], observed=True)["price"].median()
    vol = vol.merge(prices.rename("prix_median").reset_index(), on=["city", "quarter"],
                    how="left")
    vol[["pct_reservables", "pct_dispo_30"]] *= 100
    vol["trimestre"] = vol["quarter"].astype(str).map(QUARTER_LABELS)
    return vol


def tab_temporal(f: dict) -> None:
    e = evolution(tuple(f["cities"]), tuple(f["rooms"]), f["price"], f["superhost"])
    if e.empty:
        st.warning("Aucune donnée pour ces filtres.")
        return
    order = [QUARTER_LABELS[q] for q in sorted(QUARTER_LABELS)]
    specs = [("annonces", "Volume d'annonces publiées", ""),
             ("pct_reservables", "Part d'annonces réservables (prix publié)", " %"),
             ("prix_median", "Prix médian par nuit", " €"),
             ("pct_dispo_30", "Annonces avec au moins 1 nuit libre sur 30 jours", " %")]
    for row in (specs[:2], specs[2:]):
        for col, (var, title, suffix) in zip(st.columns(2), row):
            fig = go.Figure()
            for city in f["cities"]:
                s = e[e.city == city].set_index("trimestre").reindex(order)[var]
                fig.add_trace(go.Scatter(
                    x=order, y=s, name=CITIES[city], mode="lines+markers+text",
                    line=dict(color=CITY_COLORS[city], width=3), marker=dict(size=9),
                    text=[fr(v) + suffix if (pd.notna(v) and i == len(s) - 1) else ""
                          for i, v in enumerate(s)], textposition="middle right",
                    textfont=dict(size=11, color=INK), cliponaxis=False,
                    hovertemplate=f"{CITIES[city]} · %{{x}} : %{{y:,.1f}}{suffix}"
                                  "<extra></extra>"))
            fig.update_yaxes(ticksuffix=suffix, type="log" if var == "annonces" else "linear",
                             rangemode="tozero" if suffix == " %" else "normal")
            fig.update_layout(title=title + (" (échelle log)" if var == "annonces" else ""),
                              margin=dict(l=10, r=70, t=48, b=10))
            with col:
                show(fig, 360)

    pm = e.pivot_table(index="city", columns="quarter", values="prix_median", observed=True)
    if {"2026Q1", "2026Q2"} <= set(pm.columns.astype(str)):
        pm.columns = pm.columns.astype(str)
        var = {CITIES[c]: (pm.loc[c, "2026Q2"] / pm.loc[c, "2026Q1"] - 1) * 100
               for c in pm.index if pd.notna(pm.loc[c, "2026Q2"]) and pd.notna(pm.loc[c, "2026Q1"])}
        lines = [f"{c} <b>{'stable' if abs(v) < 1 else pct(v, 0, True)}</b>"
                 for c, v in var.items()]
        up = [c for c, v in var.items() if v >= 3]
        down = [c for c, v in var.items() if v <= -3]
        stable = [c for c, v in var.items() if -3 < v < 3]
        parts = ([f"hausse avant l'été : {', '.join(up)}"] if up else []) + \
                ([f"repli : {', '.join(down)}"] if down else []) + \
                ([f"stabilité : {', '.join(stable)}"] if stable else [])
        st.markdown("<div class='insight'><b>Saisonnalité — prix médian de mars à juin 2026 :</b> "
                    + " · ".join(lines) + ". Lecture : " + " ; ".join(parts) + ".</div>"
                    if var else "", unsafe_allow_html=True)
        st.write("")
    with st.expander("📘 Note méthodologique sur les snapshots Inside Airbnb", expanded=True):
        st.markdown("""
- **déc. 2025** : Inside Airbnb n'a publié **aucun prix** ce trimestre-là (colonne `price` vide
  pour les 4 villes). Ce snapshot sert à l'**analyse structurelle de l'offre** (volumes,
  disponibilités, notes) et n'apparaît pas sur les courbes de prix.
- **mars 2026** : collecte **partielle** (environ deux fois moins d'annonces) : on compare des
  **médianes et des taux**, jamais des volumes bruts d'un trimestre à l'autre.
- **30 à 45 % des annonces n'ont pas de prix** : ce sont des logements non réservables à la
  date du scraping. Leur prix n'est **jamais imputé** (c'est la cible du modèle) ; la courbe
  « part réservable » le rend visible.
- Le filtre de prix s'applique aux indicateurs de prix ; les volumes comptent toutes les
  annonces des villes, types et hôtes sélectionnés.""")

# ---------------------------------------------------------------------------
# Onglet 4 — Laboratoire IA
# ---------------------------------------------------------------------------


def tab_lab(meta: dict, f: dict) -> None:
    res = pd.DataFrame(meta["results"])
    best = meta["best_model"]
    sel = res[res["modèle"].isin([*MODEL_NAME_TO_COL, best])].copy()
    sel["Modèle"] = sel["modèle"].map(
        lambda m: MODELS_SHOWN[MODEL_NAME_TO_COL.get(m, "pred_retenu")])
    sel = sel.sort_values("mae", ascending=False)
    b = pd.Series(meta["test_metrics"])
    for col, (lab, val, sub) in zip(st.columns(4), [
            ("Modèle retenu", best.split(" — ")[0], "meilleur modèle du cours en validation"),
            ("R² (test)", fr(b.r2, 3), "Hôtes inconnus"),
            ("MAE (test)", eur(b.mae, 1), f"RMSE {eur(b.rmse, 1)}"),
            ("Erreur relative médiane", pct(b.median_ape, 1), "la moitié des logements "
                                                               "fait mieux")]):
        col.markdown(kpi(lab, val, sub), unsafe_allow_html=True)
    st.caption(f"{fr(meta['n_train'])} logements pour le modèle final, "
               f"{fr(meta['split_by_host']['calibration'])} pour la fourchette, "
               f"{fr(meta['n_test'])} pour le test. Les hôtes sont distincts.")
    form = meta["form_metrics"]
    st.write(f"Avec {meta['form_model']} sur le formulaire, la MAE atteint {eur(form['mae'], 1)}. "
             f"La fourchette couvre {pct(form['coverage_pct'], 1)} des prix du test.")
    st.caption("Le simulateur utilise uniquement les informations disponibles à la saisie. "
               "Le test du formulaire suppose que la position exacte est renseignée.")
    bench = meta.get("benchmark_test_metrics")
    if bench:
        st.caption(f"Benchmark hors programme : {meta['benchmark_model']} — MAE test "
                   f"{eur(bench['mae'], 1)}, R² {fr(bench['r2'], 3)}. Plus précis, mais non vu "
                   "en cours : il sert de point de comparaison, pas de modèle retenu.")
    st.markdown("#### Comparaison sur la validation")
    st.caption("Le modèle complet est choisi sur 12 886 annonces distinctes. "
               "Les essais préliminaires utilisent trois groupes d’hôtes en apprentissage.")

    colors = [CORAL if m == best else "#B8B8B8" for m in sel["modèle"]]
    for col, (var, title, dec, suffix) in zip(st.columns(2), [
            ("r2", "R² sur la validation (plus haut = mieux)", 3, ""),
            ("mae", "MAE sur la validation (plus bas = mieux)", 1, " €")]):
        fig = go.Figure(go.Bar(x=sel[var], y=sel["Modèle"], orientation="h",
                               marker_color=colors, cliponaxis=False,
                               text=[fr(v, dec) + suffix for v in sel[var]],
                               textposition="outside"))
        fig.update_xaxes(range=[0, sel[var].max() * 1.22], ticksuffix=suffix)
        fig.update_layout(title=title, showlegend=False)
        with col:
            show(fig, 300)
    t = sel.iloc[::-1]
    st.dataframe(pd.DataFrame({
        "Modèle": t["Modèle"], "R²": [fr(v, 3) for v in t.r2],
        "RMSE": [eur(v, 1) for v in t.rmse], "MAE": [eur(v, 1) for v in t.mae],
        "Erreur relative médiane": [pct(v, 1) for v in t.median_ape]}),
        hide_index=True, width="stretch")
    with st.expander("Voir tous les modèles en validation"):
        st.dataframe(res[["modèle", "famille", "cible", "r2_train", "r2", "rmse", "mae",
                          "median_ape", "fit_s"]].round(3), hide_index=True, width="stretch")

        extra_path = METRICS_PATH.with_name("extra_validation.json")
        if extra_path.exists():
            extra = json.loads(extra_path.read_text(encoding="utf-8"))
            if extra["n_validation"] == meta["split_by_host"]["validation"]:
                st.caption("Essais complémentaires sur les mêmes hôtes de validation")
                table = pd.DataFrame(extra["scores"]).T.sort_values("mae")
                st.dataframe(table.round(3), width="stretch")

    p = load_table("predictions_test")
    p = p[p.city.isin(f["cities"]) & p.room_type.isin(f["rooms"])]
    if p.empty:
        st.warning("Aucune prédiction de test pour ces filtres.")
        return
    st.markdown("#### Prix réel vs prix prédit")
    choice = st.segmented_control("Modèle", list(MODELS_SHOWN), default="pred_retenu",
                                  format_func=MODELS_SHOWN.get, key="lab_model") or "pred_retenu"
    c1, c2 = st.columns([1.15, 1], gap="large")
    with c1:
        s = p.sample(min(len(p), 4000), random_state=0)
        fig = go.Figure()
        for city in f["cities"]:
            x = s[s.city == city]
            fig.add_trace(go.Scattergl(
                x=x.price, y=x[choice], mode="markers", name=CITIES[city],
                marker=dict(size=5, color=CITY_COLORS[city], opacity=0.45),
                hovertemplate="réel %{x:.0f} € · prédit %{y:.0f} €<extra></extra>"))
        fig.add_trace(go.Scatter(x=[0, 1000], y=[0, 1000], mode="lines", name="y = x",
                                 line=dict(color=INK, dash="dash", width=1.5)))
        fig.update_xaxes(range=[0, 1000], title="prix réel (€)")
        fig.update_yaxes(range=[0, 1000], title="prix prédit (€)")
        fig.update_layout(title=f"{MODELS_SHOWN[choice]} — {fr(len(s))} logements du test")
        show(fig, 480)
    with c2:
        err = p.assign(ae=(p.price - p[choice]).abs(), re=(p.price - p[choice]).abs() / p.price)
        band = err.groupby("tranche_prix", observed=True).agg(
            mae=("ae", "mean"), rel=("re", "median"), n=("ae", "size")).reset_index()
        fig = go.Figure(go.Bar(
            x=band.tranche_prix.astype(str), y=band.rel * 100, marker_color=CORAL,
            text=[pct(v * 100) for v in band.rel], textposition="outside", cliponaxis=False,
            customdata=band[["mae", "n"]],
            hovertemplate="%{x}<br>erreur relative médiane %{y:.1f} %<br>MAE "
                          "%{customdata[0]:.0f} € · %{customdata[1]} logements<extra></extra>"))
        fig.update_yaxes(ticksuffix=" %", range=[0, band.rel.max() * 130])
        fig.update_layout(title="Erreur relative médiane par tranche de prix réel")
        show(fig, 260)
        by_city = err.groupby("city", observed=True).agg(
            n=("ae", "size"), MAE=("ae", "mean"), rel=("re", "median")).reset_index()
        st.dataframe(pd.DataFrame({
            "Ville": by_city.city.astype(str).map(CITIES), "Logements": by_city.n.map(fr),
            "MAE": [eur(v, 1) for v in by_city.MAE],
            "Erreur relative médiane": [pct(v * 100, 1) for v in by_city.rel]}),
            hide_index=True, width="stretch")
        st.caption(f"Erreur relative médiane comprise entre {pct(band.rel.min() * 100)} et "
                   f"{pct(band.rel.max() * 100)} selon la tranche, alors que l'erreur absolue "
                   f"passe de {eur(band.mae.iloc[0])} à {eur(band.mae.iloc[-1])} : l'erreur est "
                   "à peu près proportionnelle au prix, d'où une fourchette multiplicative.")

    st.markdown("#### Variables les plus déterminantes du modèle retenu")
    st.caption("On mélange chaque variable à tour de rôle sur un échantillon d’apprentissage. "
               "Plus l’erreur augmente, plus le modèle utilise cette variable.")
    imp = pd.DataFrame(meta["feature_importance"]).head(15).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=imp.importance_pct, y=imp.variable.map(lambda v: FEATURE_LABELS.get(v, v)),
        orientation="h", marker_color=TEAL, cliponaxis=False,
        text=[pct(v, 1) for v in imp.importance_pct], textposition="outside"))
    fig.update_xaxes(range=[0, imp.importance_pct.max() * 1.2], ticksuffix=" %",
                     title="importance relative")
    fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
    show(fig, 470)

# ---------------------------------------------------------------------------
# Onglet 5 — Architecture & méthodologie
# ---------------------------------------------------------------------------


def tab_method(meta: dict) -> None:
    st.markdown("#### Pipeline de bout en bout")
    steps = [("Collecte multi-villes / dates", "16 fichiers listings.csv.gz, 4 villes × "
                                               "4 trimestres, archives incluses"),
             ("Dédoublonnage anti-leakage", "1 ligne par logement (snapshot le plus récent), "
                                            "groupes distincts par hôte"),
             ("Nettoyage & typage", "prix sans troncature, SdB extraites du texte, t/f → 1/0, "
                                    "traitement des valeurs manquantes par modèle"),
             ("Feature engineering", "équipements (nombre + 8 indicateurs), distance Haversine "
                                     "au centre"),
             (meta["best_model"], "meilleur modèle vu en cours, sélection par MAE "
                                  "sur la validation"),
             ("Simulateur", f"{meta['form_model']} sur 29 variables")]
    cols = st.columns([1, .16] * (len(steps) - 1) + [1])
    for i, (title, body) in enumerate(steps):
        cols[2 * i].markdown(f"<div class='step'><div class='num'>{i + 1}</div><br><b>{title}"
                             f"</b><p>{body}</p></div>", unsafe_allow_html=True)
        if i < len(steps) - 1:
            cols[2 * i + 1].markdown("<div class='arrow'>›</div>", unsafe_allow_html=True)

    evo = load_table("evolution_trimestrielle")
    j = meta.get("preprocessing_journal", {})
    st.markdown("#### Volumétrie")
    for col, (lab, val) in zip(st.columns(4), [
            ("Lignes collectées", evo.annonces.sum()),
            ("Logements uniques", j.get("unique_listings", np.nan)),
            ("Logements modélisés (prix publié, filtrés)", meta["n_listings"]),
            ("Jeu de test (jamais vu à l'entraînement)", meta["n_test"])]):
        col.markdown(kpi(lab, fr(val)), unsafe_allow_html=True)

    st.markdown("#### Choix techniques")
    cards = [
        ("Objectif", "Estimer le prix affiché à la nuit, en euros."),
        ("Variables", "Exclusion du prix et de ses copies dans les champs price_quote."),
        ("Séparation", "Un hôte et ses annonces restent dans un seul groupe."),
        ("Périmètre", "Prix de 15 à 1 000 €, capacité de 1 à 16 voyageurs."),
        ("Fourchette", "Quantiles 10 % et 90 % du rapport prix observé sur prix prédit "
         "par ville, estimés sur un groupe de calibration indépendant."),
        ("Test final", "Deux modèles évalués sur les mêmes annonces."),
    ]
    for row in (cards[:3], cards[3:]):
        for col, (title, body) in zip(st.columns(3), row):
            col.markdown(f"<div class='step'><b>{title}</b><p style='font-size:.88rem'>{body}"
                         "</p></div>", unsafe_allow_html=True)
        st.write("")

    st.markdown("#### Livrables & commandes")
    st.dataframe(pd.DataFrame([
        ("Collecte", "src/data/collect_insideairbnb.py", "python src/data/collect_insideairbnb.py"),
        ("Pipeline, modèles & artefacts", "src/", "python src/train.py --rebuild"),
        ("Notebook exécuté", "notebooks/01_Projet_AirBnB_IA.ipynb",
         "jupyter nbconvert --to notebook --execute --inplace …"),
        ("Web App", "app/streamlit_app.py", "streamlit run app/streamlit_app.py"),
        ("API de prédiction", "app/api.py", "uvicorn app.api:app --reload"),
        ("Présentation", "docs/presentation/Presentation_AirBnB_IA.pptx",
         "ouvrir avec PowerPoint"),
        ("Tests", "tests/", "pytest -q"),
    ], columns=["Livrable", "Emplacement", "Commande"]), hide_index=True, width="stretch")
    sizes = {p.stem: p.stat().st_size / 1e6 for p in sorted(WEBAPP_DIR.glob("*.parquet"))}
    st.caption("Tables de l'application : " + " · ".join(
        f"{k} {fr(v, 2)} Mo" for k, v in sizes.items()))

# ---------------------------------------------------------------------------

TAB_LABELS = ["💶 Simulateur de prix IA", "🗺️ Observatoire des 4 métropoles",
              "📈 Dynamique temporelle", "🧪 Laboratoire IA & performance",
              "🧭 Architecture & méthodologie"]


def main() -> None:
    if not ensure_artifacts():
        st.stop()
    meta = load_meta()
    f = sidebar()
    header(meta)
    if not f["cities"] or not f["rooms"]:
        st.warning("Sélectionnez au moins une ville et un type de logement dans la barre "
                   "latérale : affichage de toutes les valeurs en attendant.")
        f = {**f, "cities": f["cities"] or list(CITIES),
             "rooms": f["rooms"] or list(ROOM_LABELS)}
    tabs = st.tabs(TAB_LABELS, key="onglet", on_change="rerun")
    renderers = [lambda: tab_simulator(meta), lambda: tab_observatory(f),
                 lambda: tab_temporal(f), lambda: tab_lab(meta, f), lambda: tab_method(meta)]
    for tab, render in zip(tabs, renderers):
        with tab:
            if tab.open:  # exécution paresseuse : seul l'onglet affiché est calculé
                render()


main()
