# IA - AirBnB : Prédiction des Prix

### Bordeaux · Lyon · Paris · Pays Basque — tous les snapshots Inside Airbnb

**Auteur : Joud Atallah** — M2 IA / Machine Learning

Combien coûte une nuit pour quatre personnes dans le Vieux Lyon ? On part de cet exemple du cours pour estimer les prix affichés sur Airbnb à Bordeaux, Lyon, Paris et au Pays Basque.

On compare les régressions linéaires, le KNN et Random Forest à partir des annonces d’[Inside Airbnb](https://insideairbnb.com/get-the-data/). On a aussi entraîné une forêt avec les seules informations disponibles dans le formulaire, car un hôte ne connaît pas forcément ses disponibilités sur un an.

Pour l’appartement du cours, avec deux chambres, deux lits, une salle de bain et une note de 4,79 sur 58 avis, le simulateur estime la nuit à **198 €**, avec une fourchette indicative de 140 à 291 €.

---

## Résultats clés

| Données | |
|---|---|
| Fichiers collectés | 16 (`listings.csv.gz`) = 4 villes × 4 trimestres (déc. 2025 → sept. 2026) |
| Lignes brutes | 397 647 annonces (Paris ≈ 69 %) |
| Logements uniques | 137 241 → 85 294 pour la modélisation (1 ligne par logement, prix publié, filtrage 15–1 000 €) |
| Particularité | le snapshot de **décembre 2025 ne publie aucun prix** : utilisé pour l'offre, pas pour l'IA |

### Test sur 13 404 annonces de 8 416 hôtes inconnus

| Modèle | R² | RMSE (€) | MAE (€) |
|---|---:|---:|---:|
| Régression simple, capacité seule | 0,264 | 150,15 | 104,48 |
| Régression multiple, trois variables | 0,268 | 149,77 | 104,19 |
| Régression multiple, toutes les variables | 0,608 | 109,56 | 72,30 |
| Random Forest, annonce complète | 0,672 | 100,28 | 58,44 |
| Random Forest, formulaire simulé | 0,630 | 106,51 | 62,41 |

Le simulateur utilise une forêt entraînée sur les 29 variables disponibles ou calculables à partir des champs du formulaire. Pour mesurer son erreur, on conserve les coordonnées précises des logements. Une position approximative peut donner des résultats différents. Les prix affichés ne renseignent pas sur le prix finalement payé.

Sur les mêmes 13 404 annonces, l’ancienne forêt obtenait 58,52 € avec toutes les données et 64,97 € avec le formulaire. L’écart pour les annonces complètes est trop faible pour conclure à une amélioration. Pour le formulaire, la baisse de l’erreur se retrouve dans les quatre territoires.

### Pourquoi deux forêts ?

Le fichier complet donne des informations difficiles à demander à un hôte, par exemple la disponibilité sur un an. Nous avons comparé deux façons de traiter ce problème. En validation croisée, remplacer les champs absents par les médianes de la ville donne une erreur moyenne de 64,48 €. Entraîner la forêt directement sur les données du formulaire ramène cette erreur à 61,90 €.

## Comment avons-nous choisi le modèle ?

- On garde une annonce par logement et on sépare les hôtes. Le groupe d’apprentissage contient 50 204 annonces et la validation 12 886.
- On commence par une validation croisée à trois groupes sur l’apprentissage. Un hôte ne peut pas se retrouver des deux côtés. Chaque configuration utilise 60 arbres par forêt pour limiter la durée des essais.
- La forêt globale donne une MAE de 58,18 € contre 58,46 € par ville. Ajouter une médiane des annonces proches donne 58,96 €. Les prix utilisés dans cette médiane viennent d’autres hôtes de l’apprentissage. On écarte les deux pistes.
- On compare ensuite quatre régressions et sept variantes de Random Forest sur la validation séparée, avec 150 arbres par forêt. On mesure l’erreur absolue moyenne (MAE) en euros, même quand on apprend sur le logarithme du prix.
- En validation, à réglages identiques, la forêt passe de 60,01 € sur le prix brut à 57,75 € sur le logarithme. En augmentant le nombre de tirages par arbre, on atteint 57,56 €. On teste aussi les tailles de feuille, les fractions de variables et le nombre de lignes tirées avec remise par arbre.
- Dans le notebook, le KNN par ville (20 voisins) obtient 65,42 € de MAE en validation. La forêt obtient 57,56 € sur les mêmes annonces.
- On réentraîne les deux forêts sur les 63 090 annonces d’apprentissage et de validation. On utilise 8 800 autres annonces pour calibrer les fourchettes de prix. Pour le modèle complet, le meilleur réglage en validation tire autant de lignes avec remise que de lignes disponibles, avec au moins trois exemples par feuille et la moitié des variables proposées à chaque séparation. Le test est exclu de ces étapes. Il a déjà été consulté pour les versions précédentes et sert ici à les comparer.
- Pour le contrôle chronologique, on refait la sélection et l’entraînement sur les annonces antérieures à septembre 2026. La variante Calendrier est retenue pour ce contrôle. Sur 9 638 annonces de septembre, la MAE est de 61,63 € pour le modèle complet, 64,77 € pour le formulaire et 117,73 € avec la médiane de la ville. Ce contrôle est rétrospectif et recoupe en partie le test principal. Seule une nouvelle collecte permettra une confirmation sur une période encore inconnue.

---

## Architecture du dépôt

```
.
├── src/
│   ├── config.py                  chemins, villes, centres, bornes, cas Vieux Lyon
│   ├── data/collect_insideairbnb.py   collecte multi-villes / multi-dates
│   ├── preprocessing.py           chargement, sélection, doublons, NaN, typage, outliers
│   ├── features.py                équipements, Haversine, ColumnTransformer
│   ├── train.py                   séparation des hôtes, sélection et entraînement
│   ├── tune_forest.py             19 variantes en validation croisée par hôte
│   ├── local_prices.py            essai des prix proches avec exclusion des hôtes
│   ├── forest_variants.py         variables et réglages des forêts
│   ├── evaluate_future.py         contrôle sur le dernier trimestre
│   ├── predict.py                 prix conseillé, fourchette, comparaison avec un logement type
│   ├── webapp_artifacts.py        tables Parquet légères pour la Web App
│   └── viz.py                     style graphique (palette validée daltonisme)
├── notebooks/01_Projet_AirBnB_IA.ipynb   notebook complet exécuté (chapitres 1 → 7)
├── app/streamlit_app.py           Web App « Argus IA AirBnB » (5 onglets)
├── .streamlit/config.toml         thème de l'application
├── models/                        model_metrics.json, test_predictions.csv (+ .joblib ignoré)
├── docs/
│   ├── inventaire_donnees.csv     inventaire de la collecte
│   ├── figures/                   graphiques du notebook + captures de l'app
│   └── presentation/              build_slides.py, Presentation_AirBnB_IA.pptx, SCRIPT_ORAL_RECORDING.md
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
| Refaire les essais à 60 arbres sur les données préparées | `python -m src.tune_forest` |
| Contrôles | `python -m src.compare_models` puis `python -m src.evaluate_future` |
| 2 bis. Tables de l'app seules (sans réentraîner) | `python -m src.webapp_artifacts` |
| 3. Notebook (ré-exécution) | `jupyter nbconvert --to notebook --execute --inplace notebooks/01_Projet_AirBnB_IA.ipynb` |
| 4. Web App | `streamlit run app/streamlit_app.py` → http://localhost:8501 |
| 5. Slides | `python docs/presentation/build_slides.py` |
| Tests & lint | `pytest -q` · `ruff check src app tests` |

> Les étapes 2 à 5 lisent les fichiers produits par l'étape 1 et 2 (`data/`, `models/*.joblib`),
> volontairement non versionnés : lancez la collecte puis l'entraînement après un clone.

---

## Web App « Argus IA AirBnB »

`streamlit run app/streamlit_app.py` → http://localhost:8501

| Onglet | Contenu |
|---|---|
| 💶 Simulateur de prix IA | formulaire en 4 blocs (localisation, capacité, équipements, réputation), prix conseillé au format français, fourchette 80 % et badge de confiance, jauge de position sur le marché (quartier, comparables, ville), **comparaison par étapes** du logement type de la ville vers le logement saisi, **5 logements réels similaires** (plus proches voisins) |
| 🗺️ Observatoire des 4 métropoles | KPIs comparatifs (prix médian / moyen, logements entiers, superhosts, note), carte avec zoom automatique sur la ville choisie, distributions par ville et par type de bien, top 10 des quartiers les plus chers / abordables |
| 📈 Dynamique temporelle | volume d'annonces, part réservable, prix médian, disponibilité par trimestre (déc. 2025 → sept. 2026) et note méthodologique sur les snapshots |
| 🧪 Laboratoire IA & performance | 4 modèles présentés (11 variantes en validation), réel vs prédit, erreurs par tranche de prix et par ville, variables les plus déterminantes |
| 🧭 Architecture & méthodologie | schéma du pipeline, volumétrie, choix techniques (log-prix, 85 vs 90 colonnes, anti-fuite), livrables |

**Barre latérale** : 4 scénarios en 1 clic (Vieux Lyon, studio Marais, échoppe Chartrons,
villa Biarritz) et filtres globaux (villes, type de logement, gamme de prix, superhost, trimestre).

**Performances** : l'application lit six tables Parquet pré-calculées par `src/train.py`
(`data/processed/webapp/`, ≈ 5 Mo au total) au lieu de l'historique complet (≈ 370 Mo en
mémoire), met en cache modèle et tables, et ne calcule que l'onglet ouvert
(`st.tabs(..., on_change="rerun")`). Si les tables
manquent mais que `data/processed/` existe, l'application les reconstruit seule au premier
lancement.



---

## Limites & perspectives

- Ni photos ni descriptions (standing, vue, décoration) ; prix affiché ≠ prix réellement payé.
- 4 trimestres seulement, dont un sans prix ; Paris représente ⅔ des données d'entraînement.
- Pistes : NLP sur les descriptions, vision sur les photos, fichier `calendar` (prix par date),
  régression quantile, modèles par ville.

Données : [Inside Airbnb](https://insideairbnb.com/) — licence Creative Commons Attribution 4.0.
