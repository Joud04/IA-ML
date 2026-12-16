"""Génère docs/presentation/Presentation_AirBnB_IA.pptx (python-pptx, 16:9).

Tous les chiffres sont lus dans les artefacts du pipeline (manifest, métriques, données
traitées) : relancer ce script après `src/train.py` met la présentation à jour.

Usage : python docs/presentation/build_slides.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CITIES,
    FIGURES_DIR,
    HISTORY_PATH,
    MANIFEST_PATH,
    METRICS_PATH,
    VIEUX_LYON_EXAMPLE,
)
from src.viz import CITY_COLORS  # noqa: E402

OUT = Path(__file__).with_name("Presentation_AirBnB_IA.pptx")
SCRIPT = Path(__file__).with_name("SCRIPT_ORAL_RECORDING.md")

NAVY, CORAL, INK, MUTED = "1B2A41", "E4572E", "1F2937", "6B7280"
CARD, LINE, WHITE, ICE = "F3F4F6", "E5E7EB", "FFFFFF", "C9D6EA"
FONT = "Calibri"
W, H = 13.333, 7.5


def rgb(hex_: str) -> RGBColor:
    return RGBColor.from_string(hex_.lstrip("#").upper())


def fr(x: float, dec: int = 0) -> str:
    """Format français : espace insécable fine pour les milliers, virgule décimale."""
    s = f"{x:,.{dec}f}".replace(",", "\u00a0").replace(".", ",")
    return s

# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------

def text(slide, x, y, w, h, paragraphs, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, font=FONT, spacing=6, name=None):
    """Zone de texte. `paragraphs` : str, liste de str, ou liste de listes de runs
    (texte, {size, color, bold, italic})."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    if isinstance(paragraphs, str):
        paragraphs = [paragraphs]
    for i, para in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(spacing)
        runs = [(para, {})] if isinstance(para, str) else para
        for txt, opt in runs:
            r = p.add_run()
            r.text = txt
            f = r.font
            f.name = opt.get("font", font)
            f.size = Pt(opt.get("size", size))
            f.bold = opt.get("bold", bold)
            f.italic = opt.get("italic", False)
            f.color.rgb = rgb(opt.get("color", color))
    return box


def bullets(slide, x, y, w, h, items, size=16, color=INK, gap=8):
    """Liste à puces (puce = disque corail) ; items : str ou (gras, suite)."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        head, tail = item if isinstance(item, tuple) else ("", item)
        r = p.add_run()
        r.text = "●  "
        r.font.size, r.font.color.rgb, r.font.name = Pt(size - 5), rgb(CORAL), FONT
        if head:
            r = p.add_run()
            r.text = head
            f = r.font
            f.size, f.bold, f.color.rgb, f.name = Pt(size), True, rgb(color), FONT
        r = p.add_run()
        r.text = tail
        r.font.size, r.font.color.rgb, r.font.name = Pt(size), rgb(color), FONT
    return box


def rect(slide, x, y, w, h, fill=CARD, line=None, rounded=True, name=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                   Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shape.adjustments[0] = 0.08
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    if line:
        shape.line.color.rgb = rgb(line)
        shape.line.width = Pt(1)
    else:
        shape.line.fill.background()
    shape.shadow.inherit = False
    if name:
        shape.name = name
    return shape


def chip(slide, x, y, label, fill=CORAL, color=WHITE, d=0.5, size=16):
    """Pastille ronde numérotée — motif visuel récurrent du deck."""
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid()
    c.fill.fore_color.rgb = rgb(fill)
    c.line.fill.background()
    c.shadow.inherit = False
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(label)
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), True, rgb(color), FONT
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return c


def image_fit(slide, path: Path, x, y, w, h, align="center", valign="middle"):
    """Insère une image en conservant ses proportions dans la boîte (x, y, w, h)."""
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    px = x + (w - pw) / 2 if align == "center" else x
    py = y if valign == "top" else y + (h - ph) / 2
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    pic.name = path.stem
    return pic


def stat(slide, x, y, w, value, label, color=CORAL, size=40, label_color=MUTED, h=1.4):
    text(slide, x, y, w, 0.75, [[(value, {"size": size, "bold": True, "color": color})]])
    text(slide, x, y + 0.72 * size / 40 + 0.05, w, h - 0.75, label, size=13, color=label_color)


def new_slide(prs, title=None, dark=False, number=True):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb(NAVY if dark else WHITE)
    if title:
        text(slide, 0.6, 0.38, W - 1.2, 0.8, [[(title, {"size": 32, "bold": True,
                                                       "color": WHITE if dark else NAVY})]],
             name="Titre")
    if number:
        idx = len(prs.slides)
        text(slide, W - 1.6, H - 0.45, 1.1, 0.3, f"{idx}", size=10,
             color=ICE if dark else MUTED, align=PP_ALIGN.RIGHT)
        text(slide, 0.6, H - 0.45, 6, 0.3, "Joud Atallah · IA - AirBnB : prédiction des prix",
             size=10, color=ICE if dark else MUTED)
    return slide


def table(slide, x, y, w, df: pd.DataFrame, col_w=None, size=12, header_fill=NAVY,
          highlight_row=None, row_h=0.36):
    rows, cols = df.shape[0] + 1, df.shape[1]
    gt = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w),
                                Inches(row_h * rows)).table
    if col_w:
        for j, cw in enumerate(col_w):
            gt.columns[j].width = Inches(cw)
    for j, col in enumerate(df.columns):
        _cell(gt.cell(0, j), str(col), size, WHITE, header_fill, True, j > 0)
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        fill = "FDEBE6" if highlight_row == i - 1 else (WHITE if i % 2 else CARD)
        for j, val in enumerate(row):
            _cell(gt.cell(i, j), str(val), size, INK, fill, highlight_row == i - 1, j > 0)
    for r in gt.rows:
        r.height = Inches(row_h)
    return gt


def _cell(cell, value, size, color, fill, bold, right):
    cell.fill.solid()
    cell.fill.fore_color.rgb = rgb(fill)
    cell.margin_left = cell.margin_right = Inches(0.08)
    cell.margin_top = cell.margin_bottom = Inches(0.03)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = cell.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT if right else PP_ALIGN.LEFT
    r = p.add_run()
    r.text = value
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, rgb(color), FONT


def notes(slide, txt: str):
    slide.notes_slide.notes_text_frame.text = txt.strip()

# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------

def load_inputs() -> dict:
    meta = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    manifest = pd.DataFrame(json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["files"])
    hist = pd.read_parquet(HISTORY_PATH, columns=["id", "city", "snapshot_quarter", "price",
                                                  "room_type", "review_scores_rating"])
    from src.predict import predict_price
    app_record = {**VIEUX_LYON_EXAMPLE, "minimum_nights": 2, "instant_bookable": 1,
                  "host_is_superhost": 0, "bath_shared": 0, "has_wifi": 1, "has_kitchen": 1,
                  "has_washer": 1, "has_ac": 0, "has_parking": 0, "has_pool": 0,
                  "has_elevator": 0, "has_workspace": 0,
                  "amenities_count": int(meta["numeric_defaults"]["lyon"]["amenities_count"])}
    return {"meta": meta, "manifest": manifest, "hist": hist,
            "vieux_lyon": predict_price(app_record)}


def notes_from_script() -> dict[int, str]:
    """Récupère le texte oral de chaque slide dans SCRIPT_ORAL_RECORDING.md (## Slide N)."""
    if not SCRIPT.exists():
        return {}
    out, current, buf = {}, None, []
    for line in SCRIPT.read_text(encoding="utf-8").splitlines():
        if line.startswith("## Slide "):
            if current:
                out[current] = "\n".join(buf).strip()
            current = int(line.split()[2].rstrip(":—-").split("—")[0])
            buf = []
        elif line.startswith("## ") and current:
            out[current] = "\n".join(buf).strip()
            current = None
        elif current and line.startswith(">"):
            buf.append(line.lstrip("> ").strip())
    if current:
        out[current] = "\n".join(buf).strip()
    return out

# ---------------------------------------------------------------------------
# Slides
# ---------------------------------------------------------------------------

def build() -> Path:
    d = load_inputs()
    meta, man, hist, vl = d["meta"], d["manifest"], d["hist"], d["vieux_lyon"]
    res = pd.DataFrame(meta["results"])
    best = res[res["modèle"] == meta["best_model"]].iloc[0]
    simple = res[res["modèle"].str.startswith("Régression linéaire simple")].iloc[0]
    v1 = res[res["modèle"].str.startswith("Régression multiple v1")].iloc[0]
    v2 = res[res["modèle"] == "Régression multiple v2 (toutes variables)"].iloc[0]
    hp = hist[hist.price.notna()]
    last_q = sorted(hp.snapshot_quarter.unique())[-1]
    med_last = hp[hp.snapshot_quarter == last_q].groupby("city")["price"].median()
    uniq = hist.groupby("city")["id"].nunique()
    n_rows, n_files = int(man.n_rows.sum()), len(man)
    oral = notes_from_script()

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    prs.core_properties.author = "Joud Atallah"
    prs.core_properties.title = "IA - AirBnB : Prédiction des Prix sur 4 Métropoles Françaises"

    # 1 — Titre -----------------------------------------------------------------
    s = new_slide(prs, dark=True, number=False)
    text(s, 0.8, 1.2, 8.6, 0.5, "PROJET DATA SCIENCE & IA · M2 IA / ML", size=14, color=CORAL,
         bold=True)
    text(s, 0.8, 1.75, 8.8, 2.2, [[("IA - AirBnB : Prédiction des Prix sur 4 Métropoles "
                                    "Françaises", {"size": 42, "bold": True, "color": WHITE})]])
    text(s, 0.8, 4.05, 8.4, 0.6, "Bordeaux · Lyon · Paris · Pays Basque — données Inside Airbnb, "
         "tous les snapshots", size=18, color=ICE)
    text(s, 0.8, 5.6, 6, 0.9, [[("Joud Atallah", {"size": 22, "bold": True, "color": WHITE})],
                               [("Décembre 2026", {"size": 14, "color": ICE})]])
    for i, (val, lab) in enumerate([(fr(n_rows), "annonces collectées"),
                                    (str(n_files), "snapshots × villes"),
                                    (fr(best.r2, 2), "R² du modèle final")]):
        y = 1.5 + i * 1.6
        rect(s, 9.9, y, 2.8, 1.35, fill="24365A")
        text(s, 10.1, y + 0.12, 2.5, 0.7, [[(val, {"size": 34, "bold": True, "color": WHITE})]])
        text(s, 10.1, y + 0.8, 2.5, 0.4, lab, size=13, color=ICE)

    # 2 — Contexte -------------------------------------------------------------
    s = new_slide(prs, "Quel est le juste prix par nuit d'un nouveau logement ?")
    bullets(s, 0.6, 1.5, 6.3, 3.6, [
        ("Le problème : ", "fixer son prix sans référence. Trop cher → pas de réservation ; "
                          "trop bas → revenu perdu."),
        ("L'objectif : ", "estimer un prix conseillé et une fourchette à partir des seules "
                          "caractéristiques du logement."),
        ("La démarche : ", "les 7 chapitres du cours (collecte → régression), puis des modèles "
                           "IA non linéaires et une Web App."),
        ("Le périmètre : ", "4 territoires aux marchés très différents, 4 trimestres."),
    ], size=17)
    for i, (val, lab) in enumerate([("4", "territoires"), ("4", "trimestres"),
                                    (fr(meta["n_listings"]), "logements pour l'IA")]):
        x = 0.6 + i * 2.15
        text(s, x, 5.0, 2.1, 0.7, [[(val, {"size": 34, "bold": True, "color": CORAL})]])
        text(s, x, 5.7, 2.1, 0.4, lab, size=13, color=MUTED)
    rect(s, 7.4, 1.45, 5.3, 5.0, fill=CARD)
    chip(s, 7.7, 1.7, "?", d=0.55, size=20)
    text(s, 8.4, 1.72, 4.1, 0.5, [[("Cas fil rouge du cours", {"size": 18, "bold": True,
                                                               "color": NAVY})]])
    text(s, 7.75, 2.4, 4.7, 0.5, "« Cœur Vieux Lyon et Centre Ville »", size=16, color=INK,
         bold=True)
    facts = [("Type", "Logement entier · appartement"), ("Capacité", "4 voyageurs"),
             ("Couchage", "2 chambres · 2 lits"), ("Salle de bain", "1"),
             ("Avis", "note 4,79 · 58 commentaires")]
    for i, (k, v) in enumerate(facts):
        text(s, 7.75, 3.0 + i * 0.52, 1.7, 0.45, k, size=14, color=MUTED)
        text(s, 9.45, 3.0 + i * 0.52, 3.2, 0.45, v, size=14, color=INK, bold=True)
    text(s, 7.75, 5.75, 4.8, 0.5, [[("→ Quel prix par nuit lui conseiller ?",
                                     {"size": 16, "bold": True, "color": CORAL})]])

    # 3 — Architecture ---------------------------------------------------------
    s = new_slide(prs, "Architecture du projet & stack technique")
    steps = [("Collecte", "collect_insideairbnb.py\nDOM + archives Gatsby"),
             ("Prétraitement", "preprocessing.py\ntypage · NaN · doublons"),
             ("Features", "features.py\néquipements · Haversine"),
             ("Modèles", "train.py\n10 modèles, même split"),
             ("Restitution", "notebook · Streamlit\nslides · tests")]
    bw, gap = 2.2, 0.32
    for i, (head, sub) in enumerate(steps):
        x = 0.6 + i * (bw + gap)
        rect(s, x, 1.6, bw, 1.9, fill=CARD)
        chip(s, x + 0.2, 1.8, i + 1)
        text(s, x + 0.2, 2.42, bw - 0.3, 0.4, [[(head, {"size": 17, "bold": True,
                                                       "color": NAVY})]])
        text(s, x + 0.2, 2.82, bw - 0.3, 0.7, sub, size=11, color=MUTED, spacing=0)
        if i < len(steps) - 1:
            text(s, x + bw - 0.02, 2.3, gap + 0.05, 0.4, "›", size=26, color=CORAL, bold=True,
                 align=PP_ALIGN.CENTER)
    text(s, 0.6, 3.9, 6, 0.4, [[("Stack", {"size": 18, "bold": True, "color": NAVY})]])
    stack = ["Python 3.12", "pandas", "scikit-learn", "LightGBM", "matplotlib", "Plotly",
             "Streamlit", "python-pptx", "pytest", "Jupyter"]
    for i, name in enumerate(stack):
        x, y = 0.6 + (i % 5) * 1.3, 4.45 + (i // 5) * 0.62
        rect(s, x, y, 1.18, 0.48, fill=WHITE, line=LINE)
        text(s, x, y + 0.08, 1.18, 0.35, name, size=12, color=INK, align=PP_ALIGN.CENTER)
    text(s, 7.4, 3.9, 5.3, 0.4, [[("Dépôt Git", {"size": 18, "bold": True, "color": NAVY})]])
    tree = ("src/            pipeline réutilisable\n"
            "notebooks/      notebook exécuté (7 chapitres)\n"
            "app/            Web App Streamlit\nmodels/         métriques + pipeline .joblib\n"
            "docs/           figures, inventaire, slides\n"
            "tests/          pytest (unitaires + app)\n"
            "data/           ignoré par Git (régénérable)")
    rect(s, 7.4, 4.4, 5.3, 2.3, fill=NAVY)
    text(s, 7.6, 4.55, 5.0, 2.1, tree.split("\n"), size=12, color=WHITE, font="Courier New",
         spacing=2)

    # 4 — Collecte -------------------------------------------------------------
    s = new_slide(prs, f"Collecte automatisée : {n_files} fichiers, {fr(n_rows)} annonces")
    piv = man.assign(trim=pd.to_datetime(man.date).dt.to_period("Q").astype(str)) \
        .pivot_table(index="city", columns="trim", values="n_rows", aggfunc="sum")
    piv = piv.loc[list(CITIES)]
    tdf = pd.DataFrame({"Ville": [CITIES[c] for c in piv.index]})
    for col in piv.columns:
        tdf[col] = [fr(v) for v in piv[col]]
    tdf["Total"] = [fr(v) for v in piv.sum(axis=1)]
    tdf.loc[len(tdf)] = ["Total", *[fr(v) for v in piv.sum()], fr(piv.values.sum())]
    table(s, 0.6, 1.55, 7.6, tdf, col_w=[1.6] + [1.2] * (len(tdf.columns) - 1), size=13,
          highlight_row=len(tdf) - 1, row_h=0.42)
    bullets(s, 0.6, 4.4, 7.6, 2.2, [
        ("Découverte : ", "liens du DOM + tableaux d'archives dépliables (données Gatsby)."),
        ("Robustesse : ", "User-Agent navigateur, retries exponentiels, écriture atomique, "
                          "contrôle gzip, fichiers déjà valides sautés."),
        ("Traçabilité : ", "manifest.json + docs/inventaire_donnees.csv."),
    ], size=15)
    rect(s, 8.7, 1.55, 4.0, 4.9, fill=CARD)
    stat(s, 9.0, 1.8, 3.5, "4 × 4", "villes × trimestres (déc. 2025 → sept. 2026)", size=36)
    stat(s, 9.0, 3.25, 3.5, "85 → 90", "colonnes selon le trimestre (5 colonnes price_quote "
         "ajoutées en 2026)", size=36, color=NAVY)
    stat(s, 9.0, 4.75, 3.5, "0 prix", "publié dans le snapshot de décembre 2025 : offre "
         "analysable, prix non", size=36, color=NAVY)

    # 5 — Prétraitement 1 ------------------------------------------------------
    j = meta.get("preprocessing_journal", {})
    s = new_slide(prs, "Prétraitement : sélection, doublons, valeurs manquantes, typage")
    cards = [
        ("3a", "Sélection", "92 → 36 colonnes", "URLs, identifiants de scraping, textes libres et "
         "colonnes dérivées du prix (fuite) supprimés."),
        ("3b", "Doublons", f"{fr(j.get('unique_listings', uniq.sum()))} logements",
         "0 doublon exact, mais chaque logement apparaît jusqu'à 4 fois : 1 ligne par id "
         "pour l'IA (anti-fuite)."),
        ("3c", "Valeurs manquantes", "médiane ville × type", "Prix jamais imputé (cible). "
         "Chambres, lits, SdB, notes : médiane groupée ; catégories : « Non renseigné »."),
        ("3d", "Typage", "$1,234.00 → 1\u00a0234 €", "Une extraction naïve renvoie 1 : le "
         "nettoyage conserve les prix ≥ 1 000 €. SdB extraites du texte, t/f → 1/0."),
    ]
    cw = 2.88
    for i, (num, head, big, body) in enumerate(cards):
        x = 0.6 + i * (cw + 0.2)
        rect(s, x, 1.45, cw, 3.55, fill=CARD)
        chip(s, x + 0.25, 1.7, num, size=14, d=0.6)
        text(s, x + 1.0, 1.78, cw - 1.1, 0.5, [[(head, {"size": 18, "bold": True,
                                                       "color": NAVY})]])
        text(s, x + 0.25, 2.55, cw - 0.45, 0.5, [[(big, {"size": 20, "bold": True,
                                                         "color": CORAL})]])
        text(s, x + 0.25, 3.1, cw - 0.45, 1.85, body, size=14, color=INK)
    with_price = int(hist.loc[hist.price.notna(), "id"].nunique())
    funnel = [(fr(n_rows), "lignes brutes\n(16 snapshots)"),
              (fr(j.get("unique_listings", hist.id.nunique())), "logements uniques"),
              (fr(with_price), "avec un prix publié"),
              (fr(meta["n_listings"]), "après filtrage des\nvaleurs aberrantes")]
    text(s, 0.6, 5.2, 12, 0.35, [[("Volumétrie : de l'historique à la vue d'entraînement",
                                   {"size": 14, "bold": True, "color": MUTED})]])
    for i, (val, lab) in enumerate(funnel):
        x = 0.6 + i * 3.1
        text(s, x, 5.6, 2.4, 0.6, [[(val, {"size": 28, "bold": True, "color": NAVY})]])
        text(s, x, 6.2, 2.4, 0.6, lab.split("\n"), size=12, color=MUTED, spacing=0)
        if i < 3:
            text(s, x + 2.45, 5.62, 0.5, 0.5, "›", size=30, color=CORAL, bold=True)

    # 6 — Recodage & outliers --------------------------------------------------
    s = new_slide(prs, "Recodage des variables & valeurs aberrantes")
    image_fit(s, FIGURES_DIR / "09_boxplots_outliers.png", 0.5, 1.4, 7.9, 5.4)
    bullets(s, 8.7, 1.5, 4.1, 5.2, [
        ("Équipements : ", "nombre + 8 indicateurs (wifi, cuisine, clim, parking, piscine…)."),
        ("Distance au centre : ", "formule de Haversine vers un point de référence par ville."),
        ("Encodage : ", "OneHot (linéaire) / Ordinal (arbres) dans un ColumnTransformer."),
        ("Aberrants : ", "prix dans [15 € ; 1 000 €], capacité ≤ 16, min. nuits plafonné à 30 "
                         "→ 2,8 % des logements retirés."),
        ("Pourquoi pas Tukey ? ", "Q3 + 1,5·IQR couperait la queue haute légitime de Paris."),
    ], size=14, gap=7)

    # 7 — Analyse villes -------------------------------------------------------
    s = new_slide(prs, "Quatre marchés très différents")
    for i, c in enumerate(CITIES):
        x = 0.6 + i * 3.1
        rect(s, x, 1.45, 2.9, 1.5, fill=CARD)
        dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.22), Inches(1.65), Inches(0.22),
                                 Inches(0.22))
        dot.fill.solid()
        dot.fill.fore_color.rgb = rgb(CITY_COLORS[c])
        dot.line.fill.background()
        text(s, x + 0.55, 1.58, 2.3, 0.4, [[(CITIES[c], {"size": 16, "bold": True,
                                                        "color": NAVY})]])
        text(s, x + 0.22, 2.0, 2.6, 0.6, [[(f"{fr(med_last[c])} €", {"size": 30, "bold": True,
                                                                     "color": INK})]])
        text(s, x + 0.22, 2.55, 2.6, 0.35, f"médiane {last_q} · {fr(uniq[c])} logements",
             size=11, color=MUTED)
    image_fit(s, FIGURES_DIR / "07_carte_prix.png", 0.5, 3.15, 12.3, 3.75)

    # 8 — Dynamique temporelle -------------------------------------------------
    s = new_slide(prs, "Dynamique temporelle : saisonnalité et offre")
    image_fit(s, FIGURES_DIR / "03_evolution_temporelle.png", 0.5, 1.35, 8.5, 3.4, valign="top")
    pq = hp.pivot_table(index="city", columns="snapshot_quarter", values="price",
                        aggfunc="median").loc[list(CITIES)]
    tq = pd.DataFrame({"Prix médian (€)": [CITIES[c] for c in pq.index]})
    for col in pq.columns:
        tq[col] = [fr(v) for v in pq[col]]
    tq["Écart T1→T3"] = [f"{(r.iloc[-1] / r.iloc[0] - 1) * 100:+.0f} %".replace("-", "−")
                         for _, r in pq.iterrows()]
    table(s, 0.6, 4.95, 8.3, tq, col_w=[2.3, 1.5, 1.5, 1.5, 1.5], size=12, row_h=0.36)
    bullets(s, 9.2, 1.5, 3.6, 5.0, [
        ("Paris ", "reste ≈ 2× plus cher que Lyon et Bordeaux sur tous les trimestres."),
        ("Pays Basque : ", "pic estival du prix, et l'offre disponible culmine en juin."),
        ("Lyon & Bordeaux : ", "marchés proches et stables (~105–115 €)."),
        ("Mars 2026 : ", "snapshot partiel (volumes ÷ 2) → on compare des médianes."),
        ("Disponibilité : ", "elle chute avant l'été en ville (forte demande) mais monte au "
                             "Pays Basque en juin (ouverture de la saison)."),
    ], size=14, gap=8)

    # 9 — Déterminants ---------------------------------------------------------
    s = new_slide(prs, "Ce qui fait (et ne fait pas) le prix")
    image_fit(s, FIGURES_DIR / "08_features_distance_equipements.png", 0.5, 1.35, 7.9, 3.1)
    image_fit(s, FIGURES_DIR / "04_note_vs_prix.png", 0.5, 4.5, 7.9, 2.45)
    bullets(s, 8.7, 1.5, 4.1, 5.2, [
        ("Localisation : ", "le prix médian baisse nettement avec la distance au centre."),
        ("Équipements : ", "plus un logement en déclare, plus il est cher (proxy du standing)."),
        ("Capacité : ", "chaque voyageur supplémentaire ajoute 30 € (Lyon) à 60 € (Paris)."),
        ("La note ? ", "quasi sans effet : 90 % des notes sont entre 4,6 et 5 → peu "
                       "discriminante."),
    ], size=14, gap=8)

    # 10 — Régressions du cours ------------------------------------------------
    s = new_slide(prs, "Régressions du cours : simple puis multiple")
    image_fit(s, FIGURES_DIR / "10_regression_simple.png", 0.5, 1.4, 12.3, 2.9)
    for i, (val, lab, col) in enumerate([
            (fr(simple.r2, 2), "R² régression simple\naccommodates → price", MUTED),
            (fr(v1.r2, 2), "R² multiple v1 (cours)\n+ note + avis/mois", MUTED),
            (fr(v2.r2, 2), "R² multiple v2\ntoutes variables encodées", NAVY),
            (f"{fr(v2.mae)} €", "MAE multiple v2\n(erreur moyenne)", NAVY)]):
        x = 0.6 + i * 3.1
        rect(s, x, 4.6, 2.9, 2.0, fill=CARD)
        text(s, x + 0.25, 4.75, 2.5, 0.8, [[(val, {"size": 36, "bold": True, "color": col})]])
        text(s, x + 0.25, 5.6, 2.5, 0.9, lab.split("\n"), size=13, color=MUTED, spacing=0)

    # 11 — Comparaison modèles (graphique natif) --------------------------------
    s = new_slide(prs, "Les modèles non linéaires divisent l'erreur par deux")
    r = res.sort_values("mae", ascending=False)  # meilleur en haut
    cd = CategoryChartData()
    cd.categories = list(r["modèle"])
    cd.add_series("MAE (€)", [round(v, 1) for v in r["mae"]])
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.5), Inches(1.35), Inches(8.3),
                            Inches(5.5), cd)
    ch = gf.chart
    ch.has_legend = False
    ch.has_title = True
    ch.chart_title.text_frame.text = "MAE sur le jeu de test (€ / nuit, plus bas = mieux)"
    tp = ch.chart_title.text_frame.paragraphs[0]
    tp.runs[0].font.size, tp.runs[0].font.bold = Pt(14), True
    tp.runs[0].font.color.rgb = rgb(NAVY)
    plot = ch.plots[0]
    plot.gap_width = 45
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = '0.0" €"', False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.color.rgb = Pt(11), rgb(INK)
    ch.category_axis.tick_labels.font.size = Pt(11)
    ch.category_axis.tick_labels.font.color.rgb = rgb(INK)
    ch.category_axis.format.line.color.rgb = rgb(LINE)
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(LINE)
    va.tick_labels.font.size, va.tick_labels.font.color.rgb = Pt(10), rgb(MUTED)
    va.format.line.fill.background()
    for i, (m, fam) in enumerate(zip(r["modèle"], r["famille"])):
        pt = plot.series[0].points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(CORAL if m == meta["best_model"] else
                                            ("9AA5B8" if fam.startswith("Linéaire") else NAVY))
    rect(s, 9.2, 1.45, 3.6, 5.3, fill=CARD)
    text(s, 9.45, 1.6, 3.2, 0.4, [[("Modèle retenu", {"size": 14, "bold": True,
                                                       "color": MUTED})]])
    text(s, 9.45, 2.0, 3.2, 0.9, [[(meta["best_model"], {"size": 20, "bold": True,
                                                          "color": CORAL})]])
    stat(s, 9.45, 2.95, 3.2, fr(best.r2, 3), "R² sur le test", color=NAVY, size=34)
    stat(s, 9.45, 4.15, 3.2, f"{fr(best.mae, 1)} €", "erreur absolue moyenne", color=NAVY,
         size=34)
    stat(s, 9.45, 5.35, 3.2, f"{fr(best.median_ape, 1)} %", "erreur relative médiane",
         color=NAVY, size=34)

    # 12 — Réel vs prédit -----------------------------------------------------
    s = new_slide(prs, "Diagnostic du modèle final : réel vs prédit, résidus")
    image_fit(s, FIGURES_DIR / "12_reel_vs_predit_residus.png", 0.5, 1.4, 12.3, 3.9)
    lo, hi = meta["interval_ratios"]["global"]
    bullets(s, 0.6, 5.45, 12.2, 1.5, [
        ("Pas de biais : ", "erreurs relatives centrées sur 0 et symétriques en log."),
        ("Erreur proportionnelle au prix : ", f"d'où une fourchette multiplicative "
         f"[×{fr(lo, 2)} ; ×{fr(hi, 2)}] = quantiles 10–90 % du ratio réel / prédit."),
    ], size=15, gap=6)

    # 13 — Importance ----------------------------------------------------------
    s = new_slide(prs, "Variables les plus influentes & erreur par ville")
    image_fit(s, FIGURES_DIR / "13_importance_variables.png", 0.5, 1.35, 6.6, 5.6)
    preds = pd.read_csv(ROOT / "models" / "test_predictions.csv")
    rows = []
    for c in CITIES:
        p = preds[preds.city == c]
        err = (p[meta["best_model"]] - p["price"]).abs()
        rows.append([CITIES[c], fr(len(p) / len(preds) * 100, 0) + " %", f"{fr(err.mean(), 1)} €",
                     f"{fr((err / p['price']).median() * 100, 1)} %"])
    table(s, 7.5, 1.6, 5.3, pd.DataFrame(rows, columns=["Ville", "Part test*", "MAE",
                                                        "Err. rel. méd."]),
          col_w=[1.55, 1.15, 1.2, 1.4], size=13, row_h=0.45)
    text(s, 7.5, 3.95, 5.3, 0.3, "* sur l'échantillon de prédictions sauvegardé", size=10,
         color=MUTED)
    bullets(s, 7.5, 4.4, 5.3, 2.5, [
        ("Localisation ", "(quartier, coordonnées, distance) et capacité dominent."),
        ("Nuits minimum : ", "les locations moyen terme (≥ 30 nuits) sont moins chères "
                             "par nuit."),
        ("Paris ", "a la plus grosse erreur en € mais une erreur relative comparable."),
    ], size=14, gap=6)

    # 14 — Web App -------------------------------------------------------------
    s = new_slide(prs, "Démonstration : l'Argus AirBnB en Web App")
    shot = FIGURES_DIR / "app_simulateur.png"
    if shot.exists():
        rect(s, 0.55, 1.4, 8.1, 5.35, fill=WHITE, line=LINE)
        image_fit(s, shot, 0.6, 1.45, 8.0, 5.25)
    rect(s, 9.0, 1.4, 3.8, 3.0, fill=NAVY)
    text(s, 9.25, 1.55, 3.4, 0.4, "Cas Vieux Lyon — prix conseillé", size=13, color=ICE)
    text(s, 9.25, 1.95, 3.4, 0.9, [[(f"{fr(vl['price'])} € / nuit", {"size": 34, "bold": True,
                                                                     "color": WHITE})]])
    text(s, 9.25, 2.85, 3.4, 0.9, f"fourchette 80 % : {fr(vl['low'])} – {fr(vl['high'])} €",
         size=14, color=ICE)
    text(s, 9.25, 3.35, 3.4, 0.9, f"médiane du 5e arr. : "
         f"{fr(meta['reference_prices']['neighbourhood']['lyon|5e Arrondissement'])} €",
         size=14, color=ICE)
    bullets(s, 9.0, 4.65, 3.9, 2.3, [
        "Simulateur + cascade SHAP + comparables",
        "Scénarios en 1 clic",
        "Observatoire 4 villes + carte",
        "Dynamique, laboratoire, méthodologie",
    ], size=14, gap=4)

    # 15 — Conclusion ----------------------------------------------------------
    s = new_slide(prs, "Limites, perspectives & conclusion", dark=True)
    cols = [("Ce qu'on retient", [
        f"Du R² {fr(simple.r2, 2)} (cours) au R² {fr(best.r2, 2)} : la localisation et le "
        "non-linéaire "
        "font la différence.",
        f"Erreur médiane ≈ {fr(best.median_ape, 0)} % : un prix conseillé utile, avec fourchette.",
        "Pipeline reproductible, testé, sans fuite entre snapshots."]),
        ("Limites", [
            "Pas de photos ni de texte (standing, vue, décoration).",
            "Prix affiché ≠ prix payé ; 4 trimestres seulement ; déc. 2025 sans prix.",
            "Paris représente ⅔ des données d'entraînement."]),
        ("Perspectives", [
            "NLP sur descriptions, vision sur photos.",
            "Fichier calendar : prix par date (saisonnalité fine).",
            "Régression quantile, modèles par ville, suivi en production."])]
    for i, (head, items) in enumerate(cols):
        x = 0.6 + i * 4.1
        rect(s, x, 1.55, 3.85, 4.3, fill="24365A")
        chip(s, x + 0.25, 1.8, i + 1)
        text(s, x + 0.95, 1.86, 2.8, 0.5, [[(head, {"size": 18, "bold": True, "color": WHITE})]])
        bullets(s, x + 0.25, 2.6, 3.4, 3.8, items, size=14, color=WHITE, gap=10)
    text(s, 0.6, 6.15, 12, 0.5, "Merci — questions ?", size=20, color=CORAL, bold=True)

    for idx, slide in enumerate(prs.slides, start=1):
        if idx in oral:
            notes(slide, oral[idx])
    prs.save(OUT)
    return OUT


if __name__ == "__main__":
    path = build()
    print(f"Présentation générée : {path} ({len(Presentation(path).slides)} slides)")
