# IA - AirBnB : Prédiction des Prix

### Bordeaux · Lyon · Paris · Pays Basque — tous les snapshots Inside Airbnb

**Auteur : Joud Atallah** — M2 IA / Machine Learning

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
│   ├── predict.py                 prix conseillé, fourchette, explications SHAP
│   └── viz.py                     style graphique (palette validée daltonisme)
├── notebooks/01_Projet_AirBnB_IA.ipynb   notebook complet exécuté (chapitres 1 → 7)
├── app/streamlit_app.py           Web App 4 onglets
├── models/                        model_metrics.json, test_predictions.csv (+ .joblib ignoré)
├── docs/
│   ├── inventaire_donnees.csv     inventaire de la collecte
│   ├── figures/                   graphiques du notebook + captures de l'app
│   └── presentation/              build_slides.py, Presentation_AirBnB_IA.pptx, SCRIPT_ORAL_RECORDING.md
├── tests/                         test_pipeline.py, test_app.py (pytest)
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
| 2. Prétraitement + entraînement | `python src/train.py --rebuild` (puis `python src/train.py` pour réentraîner sur les données déjà traitées) |
| 3. Notebook (ré-exécution) | `jupyter nbconvert --to notebook --execute --inplace notebooks/01_Projet_AirBnB_IA.ipynb` |
| 4. Web App | `streamlit run app/streamlit_app.py` → http://localhost:8501 |
| 5. Slides | `python docs/presentation/build_slides.py` |
| Tests | `pytest -q` |

> Les étapes 2 à 5 lisent les fichiers produits par l'étape 1 et 2 (`data/`, `models/*.joblib`),
> volontairement non versionnés : lancez la collecte puis l'entraînement après un clone.

---

## Web App

| Onglet | Contenu |
|---|---|
| 💶 Simulateur de prix | formulaire pré-rempli (Vieux Lyon), prix conseillé, fourchette 80 %, comparaison quartier / logements comparables, facteurs SHAP |
| 🗺️ Explorateur multi-villes | KPIs par ville, distribution des prix, types de location, top quartiers, carte interactive |
| 📈 Évolution temporelle | prix médian, volume d'annonces, disponibilité et occupation par trimestre |
| 🤖 Performance des modèles | R² / MAE des 10 modèles, réel vs prédit, importance des variables, régression simple par ville |

![Simulateur](docs/figures/app_simulateur.png)

---

## Limites & perspectives

- Ni photos ni descriptions (standing, vue, décoration) ; prix affiché ≠ prix réellement payé.
- 4 trimestres seulement, dont un sans prix ; Paris représente ⅔ des données d'entraînement.
- Pistes : NLP sur les descriptions, vision sur les photos, fichier `calendar` (prix par date),
  régression quantile, modèles par ville.

Données : [Inside Airbnb](https://insideairbnb.com/) — licence Creative Commons Attribution 4.0.
