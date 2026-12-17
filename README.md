# IA - AirBnB : Prédiction des Prix

### Bordeaux · Lyon · Paris · Pays Basque — tous les snapshots Inside Airbnb

**Auteurs : Joud Atallah & Walid Hdilou** — M2 IA / Machine Learning

Estimer le **juste prix par nuit** d'un logement Airbnb à partir de ses caractéristiques
(localisation, capacité, type de bien, équipements, avis…), sur quatre territoires français et
l'ensemble des snapshots publiés par [Inside Airbnb](https://insideairbnb.com/get-the-data/).
Le projet suit les 7 chapitres du cours (collecte → régression linéaire simple et multiple),
puis compare des modèles IA non linéaires et les intègre dans une Web App.

Cas fil rouge du cours : *« Cœur Vieux Lyon — logement entier, 4 voyageurs, 2 chambres, 2 lits,
1 salle de bain, note 4,79, 58 commentaires »* → **≈ 171 € / nuit** (fourchette 80 % : 125 – 246 €).

---

## Résultats clés

| Données | |
|---|---|
| Fichiers collectés | 16 (`listings.csv.gz`) = 4 villes × 4 trimestres (déc. 2025 → sept. 2026) |
| Lignes brutes | 397 647 annonces (Paris ≈ 69 %) |
| Logements uniques | 137 241 → 85 294 pour l'entraînement (1 ligne par logement, prix publié, filtrage 15–1 000 €) |
| Particularité | le snapshot de **décembre 2025 ne publie aucun prix** : utilisé pour l'offre, pas pour l'IA |

| Modèle (jeu de test, 17 059 logements) | R² | RMSE (€) | MAE (€) | Erreur relative médiane |
|---|---|---|---|---|
| Régression linéaire simple (`accommodates`) | 0,282 | 146,3 | 102,5 | 40,7 % |
| Régression multiple v1 (baseline du cours) | 0,286 | 145,8 | 102,4 | 40,6 % |
| Régression multiple v2 (toutes variables) | 0,620 | 106,5 | 71,6 | 28,6 % |
| Ridge — log(prix) | 0,582 | 111,6 | 64,2 | 21,4 % |
| Random Forest — log(prix) | 0,700 | 94,5 | 56,2 | 18,9 % |
| HistGradientBoosting — log(prix) | 0,741 | 87,9 | 52,9 | 17,9 % |
| LightGBM — prix | 0,754 | 85,7 | 53,6 | 18,8 % |
| **LightGBM — log(prix)** (retenu, critère MAE) | **0,749** | **86,5** | **51,9** | **17,5 %** |

Prix médian par nuit (2026 T3) : Bordeaux ≈ 108 €, Lyon ≈ 110 €, Pays Basque ≈ 140 €, Paris ≈ 218 €.
Variables les plus influentes : capacité, quartier, durée minimale de séjour, chambres, salles de bain.

Les métriques complètes sont dans `models/model_metrics.json`.

---

## Choix méthodologiques (corrections par rapport aux exemples du cours)

- **Prix sans troncature** : `"$1,234.00"` → `1234.0` (une extraction naïve donne `1`).
- **Pas de fuite entre snapshots** : un même logement apparaît jusqu'à 4 fois ; l'IA est entraînée
  sur **une ligne par `id`** (la plus récente avec un prix), split 80/20 stratifié par ville.
- **Cible jamais imputée** ; autres variables imputées par médiane `ville × type de location`.
- **Valeurs aberrantes** : bornes métier (prix ∈ [15 ; 1 000] €, capacité ≤ 16, nuits min. ≤ 365
  puis plafonnées à 30) plutôt que Tukey, qui couperait la queue haute légitime de Paris.
- **Comparaison équitable** : 10 modèles, même split, métriques toujours en euros.
- **Fourchette de confiance** empirique 80 % : quantiles 10–90 % du ratio réel / prédit sur le test.
- **Explicabilité** : contributions SHAP natives de LightGBM dans la Web App.

---

## Architecture du dépôt

```
.
├── src/
│   ├── config.py                  chemins, villes, centres, bornes, cas Vieux Lyon
│   ├── data/collect_insideairbnb.py   collecte multi-villes / multi-dates
│   ├── preprocessing.py           chargement, sélection, doublons, NaN, typage, outliers
│   ├── features.py                équipements, Haversine, ColumnTransformer
│   ├── train.py                   split, 10 modèles, sélection, sérialisation
│   ├── predict.py                 prix conseillé, fourchette, cascade SHAP vs logement type
│   ├── webapp_artifacts.py        tables Parquet légères pour la Web App
│   └── viz.py                     style graphique (palette validée daltonisme)
├── notebooks/01_Projet_AirBnB_IA.ipynb   notebook complet exécuté (chapitres 1 → 7)
├── app/streamlit_app.py           Web App « Argus IA AirBnB » (5 onglets)
├── .streamlit/config.toml         thème de l'application
├── models/                        model_metrics.json, test_predictions.csv (+ .joblib ignoré)
├── docs/
│   ├── inventaire_donnees.csv     inventaire de la collecte
│   ├── figures/                   graphiques du notebook + captures de l'app
│   └── presentation/              Presentation_AirBnB_IA.pptx (soutenance, 16 slides)
├── tests/                         test_pipeline.py, test_streamlit_app.py (pytest)
├── pyproject.toml                 configuration ruff (lint) et pytest
├── data/                          raw/ et processed/ — ignorés par Git, régénérables
└── requirements.txt
```

---

## Installation & commandes

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate   ·   Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

| Étape | Commande |
|---|---|
| 1. Collecte (≈ 2 min, ~205 Mo) | `python src/data/collect_insideairbnb.py` |
| 2. Prétraitement + entraînement + tables de l'app | `python src/train.py --rebuild` (puis `python src/train.py` pour réentraîner sur les données déjà traitées) |
| 2 bis. Tables de l'app seules (sans réentraîner) | `python -m src.webapp_artifacts` |
| 3. Notebook (ré-exécution) | `jupyter nbconvert --to notebook --execute --inplace notebooks/01_Projet_AirBnB_IA.ipynb` |
| 4. Web App | `streamlit run app/streamlit_app.py` → http://localhost:8501 |
| Tests & lint | `pytest -q` · `ruff check src app tests` |

> Les étapes 2 à 4 lisent les fichiers produits par l'étape 1 et 2 (`data/`, `models/*.joblib`),
> volontairement non versionnés : lancez la collecte puis l'entraînement après un clone.

---

## Web App « Argus IA AirBnB »

`streamlit run app/streamlit_app.py` → http://localhost:8501

| Onglet | Contenu |
|---|---|
| 💶 Simulateur de prix IA | formulaire en 4 blocs (localisation, capacité, équipements, réputation), prix conseillé au format français, fourchette 80 % et badge de confiance, jauge de position sur le marché (quartier, comparables, ville), **cascade SHAP** du logement type de la ville vers le logement saisi, **5 logements réels similaires** (plus proches voisins) |
| 🗺️ Observatoire des 4 métropoles | KPIs comparatifs (prix médian / moyen, logements entiers, superhosts, note), carte avec zoom automatique sur la ville choisie, distributions par ville et par type de bien, top 10 des quartiers les plus chers / abordables |
| 📈 Dynamique temporelle | volume d'annonces, part réservable, prix médian, disponibilité par trimestre (déc. 2025 → sept. 2026) et note méthodologique sur les snapshots |
| 🧪 Laboratoire IA & performance | 4 modèles présentés (+ les 10 comparés), réel vs prédit, erreurs par tranche de prix et par ville, variables les plus déterminantes |
| 🧭 Architecture & méthodologie | schéma du pipeline, volumétrie, choix techniques (log-prix, 85 vs 90 colonnes, anti-fuite), livrables |

**Barre latérale** : 4 scénarios en 1 clic (Vieux Lyon, studio Marais, échoppe Chartrons,
villa Biarritz) et filtres globaux (villes, type de logement, gamme de prix, superhost, trimestre).

**Performances** : l'application lit six tables Parquet pré-calculées par `src/train.py`
(`data/processed/webapp/`, ≈ 5 Mo au total) au lieu de l'historique complet (≈ 370 Mo en
mémoire), met en cache modèle et tables, et ne calcule que l'onglet ouvert
(`st.tabs(..., on_change="rerun")`). Mesuré dans le navigateur : **≈ 0,9 s** jusqu’au prix affiché
pour une nouvelle visite (contre ≈ 30 s auparavant) ; la toute première visite après le
démarrage du serveur prend ≈ 5 s (chargement des bibliothèques Python). Si les tables
manquent mais que `data/processed/` existe, l'application les reconstruit seule au premier
lancement.

![Simulateur](docs/figures/app_simulateur.png)

---

## Limites & perspectives

- Ni photos ni descriptions (standing, vue, décoration) ; prix affiché ≠ prix réellement payé.
- 4 trimestres seulement, dont un sans prix ; Paris représente ⅔ des données d'entraînement.
- Pistes : NLP sur les descriptions, vision sur les photos, fichier `calendar` (prix par date),
  régression quantile, modèles par ville.

---

## Auteurs

| Auteur | Partie présentée en soutenance |
|---|---|
| **Joud Atallah** | contexte & cas Vieux Lyon, collecte multi-villes / multi-dates, prétraitement, analyse descriptive et temporelle |
| **Walid Hdilou** | feature engineering & valeurs aberrantes, modélisation (régressions du cours, comparaison des modèles, LightGBM log-prix), limites et démonstration de la Web App |

Support de soutenance : [`docs/presentation/Presentation_AirBnB_IA.pptx`](docs/presentation/Presentation_AirBnB_IA.pptx).

Données : [Inside Airbnb](https://insideairbnb.com/) — licence Creative Commons Attribution 4.0.
