"""Web App « Argus AirBnB » — estimation du prix par nuit sur 4 territoires français.

Lancement : streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CITIES, HISTORY_PATH, METRICS_PATH, PIPELINE_PATH, TRAIN_VIEW_PATH, VIEUX_LYON_EXAMPLE,
)
from src.predict import complete_record, explain, predict_price  # noqa: E402
from src.viz import CITY_COLORS_LABEL  # noqa: E402

PREDICTIONS_PATH = ROOT / "models" / "test_predictions.csv"
UP, DOWN, INK, INK_2 = "#257de0", "#f47230", "#191919", "#666666"

FEATURE_LABELS = {
    "city": "Ville", "neighbourhood_cleansed": "Quartier", "room_type": "Type de location",
    "property_type": "Type de bien", "accommodates": "Voyageurs", "bedrooms": "Chambres",
    "beds": "Lits", "bathrooms": "Salles de bain", "bath_shared": "SdB partagée",
    "minimum_nights": "Nuits minimum", "availability_30": "Dispo. 30 j",
    "availability_90": "Dispo. 90 j", "availability_365": "Dispo. 365 j",
    "number_of_reviews": "Nombre d'avis", "number_of_reviews_ltm": "Avis 12 derniers mois",
    "reviews_per_month": "Avis / mois", "has_reviews": "A des avis",
    "review_scores_rating": "Note globale", "review_scores_accuracy": "Note exactitude",
    "review_scores_cleanliness": "Note propreté", "review_scores_checkin": "Note arrivée",
    "review_scores_communication": "Note communication",
    "review_scores_location": "Note emplacement", "review_scores_value": "Note qualité-prix",
    "host_is_superhost": "Superhost", "host_listings_count": "Annonces de l'hôte",
    "instant_bookable": "Réservation instantanée", "latitude": "Latitude",
    "longitude": "Longitude", "dist_center_km": "Distance au centre (km)",
    "amenities_count": "Nombre d'équipements", "has_wifi": "Wifi", "has_kitchen": "Cuisine",
    "has_ac": "Climatisation", "has_parking": "Parking", "has_pool": "Piscine",
    "has_washer": "Lave-linge", "has_elevator": "Ascenseur", "has_workspace": "Espace de travail",
}
AMENITIES_UI = {"has_wifi": "Wifi", "has_kitchen": "Cuisine", "has_ac": "Climatisation",
                "has_parking": "Parking", "has_pool": "Piscine", "has_washer": "Lave-linge",
                "has_elevator": "Ascenseur", "has_workspace": "Espace de travail"}
ROOM_LABELS = {"Entire home/apt": "Logement entier", "Private room": "Chambre privée",
               "Shared room": "Chambre partagée", "Hotel room": "Chambre d'hôtel"}

st.set_page_config(page_title="Argus AirBnB — Prédiction des prix", page_icon="🏠",
                   layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
div[data-testid="stMetricValue"] {font-size: 1.7rem;}
.price-card {border: 1px solid #e3e3e3; border-radius: 12px; padding: 18px 22px; background:#fafbfd;}
.price-big {font-size: 2.6rem; font-weight: 700; color: #191919; line-height: 1.1;}
.muted {color: #666666; font-size: .92rem;}
</style>""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Données & modèle (mis en cache)
# ---------------------------------------------------------------------------

HISTORY_COLS = ["id", "city", "snapshot_date", "snapshot_quarter", "room_type", "property_type",
                "neighbourhood_cleansed", "accommodates", "price", "availability_30",
                "availability_365", "review_scores_rating", "number_of_reviews",
                "host_is_superhost", "latitude", "longitude"]


@st.cache_data(show_spinner="Chargement de l'historique…")
def load_history() -> pd.DataFrame:
    df = pd.read_parquet(HISTORY_PATH, columns=HISTORY_COLS)
    df["ville"] = df["city"].map(CITIES)
    return df


@st.cache_data
def load_model_view() -> pd.DataFrame:
    df = pd.read_parquet(TRAIN_VIEW_PATH)
    df["ville"] = df["city"].map(CITIES)
    return df


@st.cache_data
def load_meta() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_predictions() -> pd.DataFrame:
    df = pd.read_csv(PREDICTIONS_PATH)
    df["ville"] = df["city"].map(CITIES)
    return df


@st.cache_resource(show_spinner="Chargement du modèle…")
def load_pipeline():
    import joblib
    return joblib.load(PIPELINE_PATH)


@st.cache_data
def comparable_median(city: str, room: str, accommodates: int) -> tuple[float, int]:
    """Prix médian des logements comparables (même ville, type, capacité)."""
    mv = load_model_view()
    sel = mv[(mv.city == city) & (mv.room_type == room) & (mv.accommodates == accommodates)]
    if len(sel) < 20:
        sel = mv[(mv.city == city) & (mv.room_type == room)]
    return float(sel["price"].median()), int(len(sel))


@st.cache_data
def neighbourhood_centroids() -> pd.DataFrame:
    return (load_model_view().groupby(["city", "neighbourhood_cleansed"])[["latitude", "longitude"]]
            .median())


def check_artifacts() -> bool:
    missing = [p for p in (HISTORY_PATH, TRAIN_VIEW_PATH, METRICS_PATH, PIPELINE_PATH)
               if not p.exists()]
    if missing:
        st.error("Artefacts manquants : " + ", ".join(p.name for p in missing))
        st.code("python src/data/collect_insideairbnb.py\npython src/train.py --rebuild")
        return False
    return True


def fr(x: float, dec: int = 0) -> str:
    return f"{x:,.{dec}f}".replace(",", " ")


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      plot_bgcolor="white", paper_bgcolor="white", font=dict(color=INK),
                      legend=dict(orientation="h", y=-0.18, title=None))
    fig.update_xaxes(gridcolor="#ececec", zeroline=False)
    fig.update_yaxes(gridcolor="#ececec", zeroline=False)
    return fig

# ---------------------------------------------------------------------------
# Onglet 1 — Simulateur
# ---------------------------------------------------------------------------

def tab_simulator(meta: dict) -> None:
    st.subheader("Estimateur Argus AirBnB")
    st.caption("Pré-rempli avec le cas du cours : « Cœur Vieux Lyon — appartement entier, "
               "4 voyageurs, 2 chambres, 2 lits, 1 SdB, note 4,79, 58 avis ».")
    city_keys = list(CITIES)
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        c1, c2 = st.columns(2)
        city = c1.selectbox("Ville", city_keys, index=city_keys.index("lyon"),
                            format_func=CITIES.get)
        hoods = meta["neighbourhoods"][city]
        default_hood = VIEUX_LYON_EXAMPLE["neighbourhood_cleansed"] if city == "lyon" else None
        hood = c2.selectbox("Quartier", hoods,
                            index=hoods.index(default_hood) if default_hood in hoods else 0)
        c1, c2 = st.columns(2)
        rooms = [r for r in ROOM_LABELS if r in meta["category_levels"]["room_type"]]
        room = c1.selectbox("Type de location", rooms, format_func=ROOM_LABELS.get)
        ptypes = meta["property_types_by_room"].get(room, meta["category_levels"]["property_type"])
        ptype = c2.selectbox("Type de bien", ptypes,
                             index=ptypes.index("Entire rental unit")
                             if "Entire rental unit" in ptypes else 0)
        c1, c2, c3, c4 = st.columns(4)
        accommodates = c1.number_input("Voyageurs", 1, 16, 4)
        bedrooms = c2.number_input("Chambres", 0, 10, 2)
        beds = c3.number_input("Lits", 0, 20, 2)
        bathrooms = c4.number_input("Salles de bain", 0.0, 8.0, 1.0, step=0.5)
        c1, c2, c3 = st.columns(3)
        rating = c1.slider("Note moyenne", 1.0, 5.0, 4.79, 0.01)
        n_reviews = c2.number_input("Nombre d'avis", 0, 3000, 58)
        min_nights = c3.number_input("Nuits minimum", 1, 30, 2)
        c1, c2, c3 = st.columns(3)
        superhost = c1.toggle("Superhost", value=False)
        instant = c2.toggle("Réservation instantanée", value=True)
        shared = c3.toggle("SdB partagée", value=False)
        amen = st.multiselect("Équipements", list(AMENITIES_UI), format_func=AMENITIES_UI.get,
                              default=["has_wifi", "has_kitchen", "has_washer"])
        n_amen = st.slider("Nombre total d'équipements déclarés", 5, 100,
                           int(meta["numeric_defaults"][city]["amenities_count"]))
        with st.expander("Position précise (optionnel)"):
            if city == "lyon" and hood == VIEUX_LYON_EXAMPLE["neighbourhood_cleansed"]:
                lat0, lon0 = VIEUX_LYON_EXAMPLE["latitude"], VIEUX_LYON_EXAMPLE["longitude"]
            else:
                lat0, lon0 = neighbourhood_centroids().loc[(city, hood)]
            c1, c2 = st.columns(2)
            lat = c1.number_input("Latitude", value=float(lat0), format="%.4f",
                                  key=f"lat_{city}_{hood}")
            lon = c2.number_input("Longitude", value=float(lon0), format="%.4f",
                                  key=f"lon_{city}_{hood}")

    record = {"city": city, "neighbourhood_cleansed": hood, "room_type": room,
              "property_type": ptype, "accommodates": accommodates, "bedrooms": bedrooms,
              "beds": beds, "bathrooms": bathrooms, "bath_shared": int(shared),
              "review_scores_rating": rating, "number_of_reviews": n_reviews,
              "reviews_per_month": None if n_reviews else 0.0,
              "minimum_nights": min_nights, "host_is_superhost": int(superhost),
              "instant_bookable": int(instant), "amenities_count": n_amen,
              "latitude": lat, "longitude": lon,
              **{k: int(k in amen) for k in AMENITIES_UI}}
    model = load_pipeline()
    pred = predict_price(record, model=model, meta=meta)
    hood_ref = meta["reference_prices"]["neighbourhood"].get(f"{city}|{hood}")
    comp_ref, comp_n = comparable_median(city, room, accommodates)

    with right:
        st.markdown(f"""
<div class="price-card">
  <div class="muted">Prix conseillé par nuit</div>
  <div class="price-big">{fr(pred['price'])} €</div>
  <div class="muted">Fourchette 80 % : <b>{fr(pred['low'])} € – {fr(pred['high'])} €</b>
  &nbsp;·&nbsp; modèle {meta['best_model']}</div>
</div>""", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        if hood_ref:
            c1.metric(f"Médiane du quartier ({hood})", f"{fr(hood_ref)} €",
                      f"{(pred['price'] / hood_ref - 1) * 100:+.0f} % vs quartier",
                      delta_color="off")
        c2.metric(f"Comparables : {CITIES[city]}, {accommodates} voyageurs ({fr(comp_n)})",
                  f"{fr(comp_ref)} €",
                  f"{(pred['price'] / comp_ref - 1) * 100:+.0f} % vs comparables",
                  delta_color="off")

        bar = go.Figure()
        bar.add_trace(go.Scatter(x=[pred["low"], pred["high"]], y=["Estimation"] * 2,
                                 mode="lines", line=dict(color="#9cc3ef", width=14),
                                 name="Fourchette 80 %", hoverinfo="skip"))
        bar.add_trace(go.Scatter(x=[pred["price"]], y=["Estimation"], mode="markers",
                                 marker=dict(size=16, color=UP, line=dict(color="white", width=2)),
                                 name="Prix conseillé",
                                 hovertemplate="Prix conseillé : %{x:.0f} €<extra></extra>"))
        for val, lab, sym in [(hood_ref, "Médiane quartier", "diamond"),
                              (comp_ref, "Médiane comparables", "square")]:
            if val:
                bar.add_trace(go.Scatter(x=[val], y=["Estimation"], mode="markers", name=lab,
                                         marker=dict(size=12, color=INK_2, symbol=sym),
                                         hovertemplate=lab + " : %{x:.0f} €<extra></extra>"))
        bar.update_xaxes(ticksuffix=" €")
        bar.update_yaxes(showticklabels=False)
        bar.update_layout(legend=dict(orientation="h", y=1.35, x=0, title=None))
        st.plotly_chart(style_fig(bar, 200).update_layout(
            margin=dict(l=10, r=10, t=50, b=10), legend=dict(y=1.45)), width="stretch")

        st.markdown("**Ce qui tire le prix vers le haut ou le bas** "
                    "<span class='muted'>(contributions SHAP, effet multiplicatif vs "
                    "logement moyen du jeu d'entraînement)</span>", unsafe_allow_html=True)
        contrib = explain(record, model=model, top=8)
        if contrib.empty:
            st.info("Explication locale disponible uniquement pour le modèle LightGBM.")
        else:
            contrib["libellé"] = [
                f"{FEATURE_LABELS.get(v, v)} = {val if isinstance(val, str) else fr(float(val), 1 if float(val) % 1 else 0)}"
                for v, val in zip(contrib["variable"], contrib["valeur"])]
            contrib = contrib.iloc[::-1]
            fig = go.Figure(go.Bar(
                x=contrib["effet_pct"], y=contrib["libellé"], orientation="h",
                marker_color=[UP if v > 0 else DOWN for v in contrib["effet_pct"]],
                text=[f"{v:+.0f} %" for v in contrib["effet_pct"]], textposition="outside",
                hovertemplate="%{y}<br>effet : %{x:+.1f} %<extra></extra>"))
            span = contrib["effet_pct"].abs().max() * 1.35
            fig.update_traces(cliponaxis=False)
            fig.update_xaxes(title="effet sur le prix (%)", ticksuffix=" %", range=[-span, span])
            st.plotly_chart(style_fig(fig, 340).update_layout(showlegend=False),
                            width="stretch")
    with st.expander("Voir l'enregistrement transmis au modèle"):
        st.json({k: v for k, v in complete_record(record, meta).items()})

# ---------------------------------------------------------------------------
# Onglet 2 — Explorateur multi-villes
# ---------------------------------------------------------------------------

def tab_explorer(hist: pd.DataFrame) -> None:
    st.subheader("Explorateur multi-villes")
    quarters = sorted(hist.loc[hist.price.notna(), "snapshot_quarter"].unique())
    c1, c2, c3 = st.columns([1.2, 1.4, 1])
    cities = c1.multiselect("Villes", list(CITIES), default=list(CITIES), format_func=CITIES.get)
    rooms = c2.multiselect("Types de location", list(ROOM_LABELS), default=list(ROOM_LABELS),
                           format_func=ROOM_LABELS.get)
    quarter = c3.selectbox("Trimestre", quarters, index=len(quarters) - 1)
    d = hist[hist.city.isin(cities) & hist.room_type.isin(rooms)
             & (hist.snapshot_quarter == quarter)]
    dp = d[d.price.between(15, 1000)]
    if dp.empty:
        st.warning("Aucune annonce pour ces filtres.")
        return

    cols = st.columns(len(cities) or 1)
    for col, city in zip(cols, cities):
        x, xp = d[d.city == city], dp[dp.city == city]
        col.markdown(f"**{CITIES[city]}**")
        col.metric("Prix médian / nuit", f"{fr(xp.price.median())} €" if len(xp) else "—")
        col.metric("Annonces", fr(len(x)))
        col.caption(f"Note moy. {x.review_scores_rating.mean():.2f} · "
                    f"{(x.room_type == 'Entire home/apt').mean() * 100:.0f} % logements entiers · "
                    f"{x.host_is_superhost.mean() * 100:.0f} % superhosts")

    c1, c2 = st.columns(2)
    fig = go.Figure()
    for city in cities:  # boîtes précalculées : moustaches de Tukey (1,5 × IQR)
        pr = dp.loc[dp.city == city, "price"]
        if pr.empty:
            continue
        q1, med, q3 = pr.quantile([.25, .5, .75])
        lo_f, hi_f = max(pr.min(), q1 - 1.5 * (q3 - q1)), min(pr.max(), q3 + 1.5 * (q3 - q1))
        fig.add_trace(go.Box(name=CITIES[city], q1=[q1], median=[med], q3=[q3],
                             lowerfence=[lo_f], upperfence=[hi_f],
                             marker_color=CITY_COLORS_LABEL[CITIES[city]], boxpoints=False))
    fig.update_yaxes(title="prix / nuit (€)")
    fig.update_layout(title="Distribution des prix (moustaches de Tukey)", showlegend=False)
    c1.plotly_chart(style_fig(fig), width="stretch")
    rt = (dp.groupby(["ville", "room_type"])["price"].median().reset_index()
          .assign(type=lambda x: x.room_type.map(ROOM_LABELS)))
    fig = px.bar(rt, x="type", y="price", color="ville", barmode="group",
                 color_discrete_map=CITY_COLORS_LABEL, text_auto=".0f",
                 labels={"price": "prix médian (€)", "type": ""})
    fig.update_layout(title="Prix médian par type de location")
    c2.plotly_chart(style_fig(fig), width="stretch")

    c1, c2 = st.columns([1, 1.25])
    city_rank = c1.selectbox("Classement des quartiers — ville", cities, format_func=CITIES.get)
    q = (dp[dp.city == city_rank].groupby("neighbourhood_cleansed")["price"]
         .agg(["median", "size"]).query("size >= 20").sort_values("median").tail(15).reset_index())
    fig = px.bar(q, x="median", y="neighbourhood_cleansed", orientation="h", text_auto=".0f",
                 hover_data={"size": True},
                 color_discrete_sequence=[CITY_COLORS_LABEL[CITIES[city_rank]]],
                 labels={"median": "prix médian (€)", "neighbourhood_cleansed": "",
                         "size": "annonces"})
    fig.update_layout(title=f"Top 15 quartiers les plus chers — {CITIES[city_rank]}")
    c1.plotly_chart(style_fig(fig, 470), width="stretch")
    pt = (dp[dp.city == city_rank].groupby("property_type")["price"].agg(["median", "size"])
          .query("size >= 20").sort_values("size", ascending=False).head(12))
    c1.dataframe(pt.rename(columns={"median": "prix médian €", "size": "annonces"}).round(0),
                 width="stretch")

    m = dp[dp.city == city_rank]
    m = m.sample(min(len(m), 12000), random_state=0)
    lo, hi = m.price.quantile([.05, .95])
    fig = px.scatter_map(m, lat="latitude", lon="longitude", color="price",
                         range_color=(lo, hi), color_continuous_scale=["#cfe3fa", "#257de0", "#0b2f5c"],
                         hover_data={"price": ":.0f", "neighbourhood_cleansed": True,
                                     "accommodates": True, "latitude": False, "longitude": False},
                         labels={"price": "€ / nuit"}, zoom=11 if city_rank != "pays-basque" else 9,
                         map_style="carto-positron", opacity=0.7)
    fig.update_traces(marker=dict(size=5))
    fig.update_layout(title=f"Carte des annonces — {CITIES[city_rank]} (échantillon ≤ 12 000)")
    c2.plotly_chart(style_fig(fig, 640), width="stretch")

# ---------------------------------------------------------------------------
# Onglet 3 — Évolution temporelle
# ---------------------------------------------------------------------------

@st.cache_data
def temporal_stats() -> pd.DataFrame:
    hist = load_history().assign(dispo=lambda d: (d.availability_30 > 0) * 100.0,
                                 occ=lambda d: 100 - d.availability_365 / 365 * 100)
    return hist.groupby(["ville", "snapshot_quarter"]).agg(
        prix_median=("price", "median"), annonces=("id", "size"),
        dispo_30=("dispo", "mean"), occupation=("occ", "mean")).reset_index()


def tab_temporal(hist: pd.DataFrame) -> None:
    st.subheader("Évolution temporelle (snapshots trimestriels Inside Airbnb)")
    st.caption("Le snapshot de décembre 2025 (2025Q4) ne publie aucun prix : il n'apparaît "
               "que sur les courbes d'offre et de disponibilité.")
    ts = temporal_stats()
    specs = [("prix_median", "Prix médian par nuit (€)"), ("annonces", "Nombre d'annonces"),
             ("dispo_30", "Annonces avec ≥ 1 nuit libre sur 30 jours (%)"),
             ("occupation", "Jours non disponibles sur 365 (%) — proxy d'occupation")]
    for row in (specs[:2], specs[2:]):
        cols = st.columns(2)
        for col, (var, title) in zip(cols, row):
            fig = px.line(ts.dropna(subset=[var]), x="snapshot_quarter", y=var, color="ville",
                          markers=True, color_discrete_map=CITY_COLORS_LABEL,
                          labels={"snapshot_quarter": "trimestre", var: ""},
                          log_y=(var == "annonces"))
            fig.update_traces(marker=dict(size=9), line=dict(width=2.5))
            fig.update_layout(title=title, hovermode="x unified")
            col.plotly_chart(style_fig(fig), width="stretch")
    st.dataframe(ts.pivot(index="snapshot_quarter", columns="ville",
                          values=["prix_median", "annonces"]).round(1), width="stretch")

# ---------------------------------------------------------------------------
# Onglet 4 — Performance & explicabilité
# ---------------------------------------------------------------------------

def tab_performance(meta: dict) -> None:
    st.subheader("Performance & explicabilité des modèles")
    res = pd.DataFrame(meta["results"])
    best = meta["best_model"]
    c1, c2, c3, c4 = st.columns(4)
    b = res[res["modèle"] == best].iloc[0]
    c1.metric("Modèle retenu", best.split(" — ")[0])
    c1.caption(f"cible : {best.split(' — ')[-1]} · sélection par MAE")
    c2.metric("R² (test)", f"{b.r2:.3f}")
    c3.metric("MAE (test)", f"{b.mae:.1f} €")
    c4.metric("Erreur relative médiane", f"{b.median_ape:.1f} %")
    st.caption(f"{fr(meta['n_listings'])} logements uniques · train {fr(meta['n_train'])} / "
               f"test {fr(meta['n_test'])} · split 80/20 stratifié par ville, 1 ligne par logement.")

    r = res.sort_values("mae", ascending=False)
    colors = [UP if m == best else ("#9cc3ef" if f != "Linéaire" else "#a8a8a8")
              for m, f in zip(r["modèle"], r["famille"])]
    c1, c2 = st.columns(2)
    for col, var, title, fmt in [(c1, "r2", "R² sur le test (↑)", ".3f"),
                                 (c2, "mae", "MAE sur le test, € (↓)", ".1f")]:
        fig = go.Figure(go.Bar(x=r[var], y=r["modèle"], orientation="h", marker_color=colors,
                               text=[format(v, fmt) for v in r[var]], textposition="outside",
                               cliponaxis=False))
        fig.update_xaxes(range=[0, r[var].max() * 1.15])
        fig.update_layout(title=title, showlegend=False)
        col.plotly_chart(style_fig(fig, 430), width="stretch")
    st.dataframe(res.rename(columns={"median_ape": "erreur_rel_médiane_%"}).round(3),
                 width="stretch", hide_index=True)

    preds = load_predictions()
    model_cols = [c for c in preds.columns if c not in
                  ("id", "city", "ville", "neighbourhood_cleansed", "room_type",
                   "accommodates", "price")]
    c1, c2 = st.columns([1.1, 1])
    choice = c1.selectbox("Réel vs prédit — modèle", model_cols, index=len(model_cols) - 1)
    fig = px.scatter(preds, x="price", y=choice, color="ville", opacity=0.35,
                     color_discrete_map=CITY_COLORS_LABEL,
                     labels={"price": "prix réel (€)", choice: "prix prédit (€)"},
                     hover_data={"neighbourhood_cleansed": True, "accommodates": True})
    fig.add_trace(go.Scatter(x=[0, 1000], y=[0, 1000], mode="lines", name="y = x",
                             line=dict(color=INK, dash="dash", width=1.5)))
    fig.update_traces(marker=dict(size=4), selector=dict(mode="markers"))
    fig.update_xaxes(range=[0, 1000]); fig.update_yaxes(range=[0, 1000])
    c1.plotly_chart(style_fig(fig, 520), width="stretch")

    imp = pd.DataFrame(meta["feature_importance"]).head(20).iloc[::-1]
    imp["libellé"] = imp["variable"].map(lambda v: FEATURE_LABELS.get(v, v))
    fig = go.Figure(go.Bar(x=imp["importance_pct"], y=imp["libellé"], orientation="h",
                           marker_color=UP, text=[f"{v:.1f} %" for v in imp["importance_pct"]],
                           textposition="outside", cliponaxis=False))
    fig.update_xaxes(range=[0, imp["importance_pct"].max() * 1.2])
    fig.update_layout(title="Variables les plus influentes (gain LightGBM)", showlegend=False)
    c2.plotly_chart(style_fig(fig, 520), width="stretch")

    st.markdown("**7a — Régression linéaire simple `accommodates → price` par ville**")
    st.dataframe(pd.DataFrame(meta["simple_regression_by_city"]).round(3), width="stretch",
                 hide_index=True)

# ---------------------------------------------------------------------------

def main() -> None:
    st.title("🏠 IA - AirBnB : prédiction des prix")
    st.markdown("<span class='muted'>Bordeaux · Lyon · Paris · Pays Basque — données Inside "
                "Airbnb, tous snapshots · Projet de Joud Atallah</span>",
                unsafe_allow_html=True)
    if not check_artifacts():
        st.stop()
    meta, hist = load_meta(), load_history()
    t1, t2, t3, t4 = st.tabs(["💶 Simulateur de prix", "🗺️ Explorateur multi-villes",
                              "📈 Évolution temporelle", "🤖 Performance des modèles"])
    with t1:
        tab_simulator(meta)
    with t2:
        tab_explorer(hist)
    with t3:
        tab_temporal(hist)
    with t4:
        tab_performance(meta)


main()
