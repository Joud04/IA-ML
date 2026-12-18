# IA - AirBnB : Prédiction des Prix

### Bordeaux · Lyon · Paris · Pays Basque — tous les snapshots Inside Airbnb

**Auteurs : Joud Atallah & Walid Hdilou** — M2 IA / Machine Learning

Combien coûte une nuit pour quatre personnes dans le Vieux Lyon ? On part de cet exemple du cours pour estimer les prix affichés sur Airbnb à Bordeaux, Lyon, Paris et au Pays Basque.

On compare les modèles vus en cours (régressions linéaires simple et multiple, arbre de décision, KNN, Random Forest, réseaux de neurones) à partir des annonces d’[Inside Airbnb](https://insideairbnb.com/get-the-data/). On a aussi entraîné un modèle avec les seules informations disponibles dans le formulaire, car un hôte ne connaît pas forcément ses disponibilités sur un an. **Le modèle retenu est Random Forest**, le meilleur modèle du programme ; le Gradient Boosting, hors programme, sert uniquement de point de comparaison.

Pour l’appartement du cours, avec deux chambres, deux lits, une salle de bain et une note de 4,79 sur 58 avis, le simulateur estime la nuit à **197 €**, avec une fourchette indicative de 139 à 289 €.

---

## 📦 Livrables & liens

| Livrable | Lien |
|---|---|
| **Tableau Trello (répartition des tâches Joud / Walid)** | https://trello.com/b/tgmfYytc/projet-air-bnb |
| **Support de présentation (15 slides)** | https://github.com/Joud04/IA-ML/blob/main/docs/presentation/Airbnb_Soutenance.html — fichier HTML autonome : le télécharger puis l'ouvrir dans un navigateur (GitHub n'affiche que le code source) |
| **Web App déployée (Streamlit Community Cloud)** | https://fwq94svtlw4xebwakgba7x.streamlit.app/ — en local : `streamlit run app/streamlit_app.py` |
| **API de prédiction (FastAPI)** | en local : `uvicorn app.api:app --reload` → documentation interactive http://127.0.0.1:8000/docs |
| **Notebook exécuté (démarche commentée)** | [`notebooks/01_Projet_AirBnB_IA.ipynb`](notebooks/01_Projet_AirBnB_IA.ipynb) |

---

## Résultats clés

| Données | |
|---|---|
| Fichiers collectés | 16 (`listings.csv.gz`) = 4 villes × 4 trimestres (déc. 2025 → sept. 2026) |
| Lignes brutes | 397 647 annonces (Paris ≈ 69 %) |
| Logements uniques | 137 241 → 87 451 avec un prix publié → 85 294 pour la modélisation (1 ligne par logement ; filtres, dont prix de 15 à 1 000 € : 2 157 logements écartés, ≈ 2,5 %) |
| Particularité | le snapshot de **décembre 2025 ne publie aucun prix** : utilisé pour l'offre, pas pour l'IA |

### Test sur 13 404 annonces de 8 416 hôtes inconnus

| Modèle | R² | RMSE (€) | MAE (€) |
|---|---:|---:|---:|
| Régression simple, capacité seule | 0,264 | 150,15 | 104,48 |
| Régression multiple, trois variables | 0,268 | 149,77 | 104,19 |
| Régression multiple, toutes les variables | 0,608 | 109,56 | 72,30 |
| **Random Forest, annonce complète (modèle retenu)** | **0,672** | **100,28** | **58,44** |
| **Random Forest, formulaire du simulateur** | **0,630** | **106,51** | **62,41** |
| *Benchmark hors programme : Gradient Boosting, annonce complète* | *0,706* | *94,83* | *55,70* |

## Comment avons-nous choisi les modèles ?

On sépare les hôtes en quatre groupes. On apprend sur 50 204 annonces et on compare les modèles sur 12 886 autres annonces. On privilégie l’erreur absolue moyenne (MAE) car elle exprime l’écart moyen en euros par nuit, et on rapporte aussi le R² et le RMSE vus en cours. **Règle de choix : le meilleur modèle du programme du cours sur la validation.**

- Dans les essais sur trois groupes d’hôtes de l’apprentissage, la forêt globale donne 58,18 € contre 58,46 € par ville. Ajouter les prix des logements proches donne 58,96 €.
- Sur la validation séparée, le KNN donne 65,42 € et Random Forest 57,56 €. Hors programme, le Gradient Boosting donne 57,20 € sur le prix brut et 54,75 € sur le logarithme du prix augmenté de 1 : il est gardé comme benchmark.
- Sur les mêmes annonces de validation, le meilleur arbre seul donne 66,85 € de MAE. Les réseaux à une et deux couches cachées donnent respectivement 57,60 € et 57,47 €, à 0,1 € de la forêt : on garde Random Forest, réglée par validation croisée sur les groupes d’hôtes et plus simple à expliquer.
- Le formulaire utilise 29 variables. Sur la validation, la forêt donne 61,49 € (60,15 € pour le boosting de comparaison) ; c’est elle qui alimente le simulateur. La simulation conserve la position précise du logement.

On réentraîne les modèles sur 63 090 annonces. Les 8 800 annonces de calibration servent à calculer les fourchettes de prix. Le test reste à part. Il a déjà été consulté pour les versions précédentes.

Pour le contrôle chronologique, on refait la sélection et l'entraînement avec les données antérieures à septembre. Sur 9 638 annonces de septembre, la MAE atteint 61,63 € pour la forêt sur les annonces complètes (59,50 € pour le boosting) et 64,77 € pour le formulaire. Ce contrôle recoupe en partie le test principal.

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
│   ├── extra_validation.py        KNN, arbres de décision et réseaux de neurones
│   ├── tune_forest.py             19 variantes en validation croisée par hôte
│   ├── local_prices.py            essai des prix proches avec exclusion des hôtes
│   ├── forest_variants.py         variables et réglages des forêts
│   ├── evaluate_future.py         contrôle sur le dernier trimestre
│   ├── predict.py                 prix conseillé, fourchette, comparaison avec un logement type
│   ├── webapp_artifacts.py        tables Parquet légères pour la Web App
│   ├── runtime_assets.py          archive des artefacts d'exécution (GitHub Release)
│   └── viz.py                     style graphique (palette validée daltonisme)
├── notebooks/01_Projet_AirBnB_IA.ipynb   notebook complet exécuté (chapitres 1 → 7)
├── app/
│   ├── streamlit_app.py           Web App « Argus IA AirBnB » (5 onglets)
│   ├── api.py                     API FastAPI : GET /health, POST /predict
│   └── requirements.txt           dépendances allégées pour le déploiement cloud
├── .streamlit/config.toml         thème de l'application
├── models/                        model_metrics.json, test_predictions.csv (+ .joblib ignoré)
├── docs/
│   ├── inventaire_donnees.csv     inventaire de la collecte
│   ├── figures/                   graphiques du notebook + captures de l'app
│   └── presentation/              Airbnb_Soutenance.html (soutenance, 15 slides)
├── tests/                         pipeline, forêts, Web App, API, artefacts (pytest)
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
| Comparaisons complémentaires | `python -m src.extra_validation` |
| Contrôles | `python -m src.compare_models` puis `python -m src.evaluate_future` |
| 2 bis. Tables de l'app seules (sans réentraîner) | `python -m src.webapp_artifacts` |
| 3. Notebook (ré-exécution) | `jupyter nbconvert --to notebook --execute --inplace notebooks/01_Projet_AirBnB_IA.ipynb` |
| 4. Web App | `streamlit run app/streamlit_app.py` → http://localhost:8501 |
| 5. API de prédiction | `uvicorn app.api:app --reload` → http://127.0.0.1:8000/docs |
| Artefacts sans réentraîner | `python -m src.runtime_assets --download` (modèle + tables depuis la Release) |
| Tests & lint | `pytest -q` · `ruff check src app tests` |

> Les étapes 2 à 5 lisent les fichiers produits par les étapes 1 et 2 (`data/`, `models/*.joblib`),
> volontairement non versionnés : après un clone, lancez la collecte puis l'entraînement, ou
> récupérez directement le modèle et les tables avec `python -m src.runtime_assets --download`.

### API de prédiction

```bash
uvicorn app.api:app --reload
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"city": "lyon", "neighbourhood": "5e Arrondissement", "accommodates": 4,
          "bedrooms": 2, "beds": 2, "bathrooms": 1, "amenities": ["wifi", "kitchen", "washer"],
          "rating": 4.79, "number_of_reviews": 58, "latitude": 45.7622, "longitude": 4.8271}'
```

`GET /health` renvoie le statut et les métriques de test du modèle retenu (R², MAE, RMSE, erreur
relative médiane) ; `POST /predict` valide la saisie (ville, quartier connu, capacité 1–16,
équipements…) et renvoie le prix conseillé, la fourchette indicative 80 % et l'écart à la médiane
du quartier. Les champs facultatifs reprennent les valeurs par défaut du simulateur (30 équipements,
2 nuits minimum, réservation instantanée ; position = centre du quartier si elle n'est pas
fournie) : l'exemple ci-dessus renvoie le même prix que la Web App pour le cas Vieux Lyon (≈ 197 €).

### Déploiement sur Streamlit Community Cloud

Le dépôt ne contient ni données brutes ni modèle (`.joblib`, ≈ 64 Mo). Au premier démarrage,
l'application télécharge une archive (`argus_runtime.zip`, ≈ 68 Mo : modèle du simulateur + six
tables Parquet) publiée en GitHub Release :

```bash
python -m src.runtime_assets --bundle dist/argus_runtime.zip
gh release create runtime-v1 dist/argus_runtime.zip --repo Joud04/IA-ML \
   --title "Artefacts d'exécution v1" \
   --notes "Modèle Random Forest du simulateur et tables Parquet de la Web App"
```

Puis sur https://share.streamlit.io : dépôt `Joud04/IA-ML`, branche `main`, fichier principal
`app/streamlit_app.py`, Python 3.12 (les dépendances allégées de `app/requirements.txt` sont
utilisées). Une autre source d'artefacts peut être indiquée via le secret ou la variable
d'environnement `ARGUS_RUNTIME_URL`.

---

## Web App « Argus IA AirBnB »

`streamlit run app/streamlit_app.py` → http://localhost:8501

| Onglet | Contenu |
|---|---|
| 💶 Simulateur de prix IA | formulaire en 4 blocs (localisation, capacité, équipements, réputation), prix conseillé au format français, fourchette 80 % et badge de confiance, jauge de position sur le marché (quartier, comparables, ville), **comparaison par étapes** du logement type de la ville vers le logement saisi, **5 logements réels similaires** (plus proches voisins) |
| 🗺️ Observatoire des 4 métropoles | KPIs comparatifs (prix médian / moyen, logements entiers, superhosts, note), carte avec zoom automatique sur la ville choisie, distributions par ville et par type de bien, top 10 des quartiers les plus chers / abordables |
| 📈 Dynamique temporelle | volume d'annonces, part réservable, prix médian, disponibilité par trimestre (déc. 2025 → sept. 2026) et note méthodologique sur les snapshots |
| 🧪 Laboratoire IA & performance | 4 modèles présentés (13 variantes et 6 essais complémentaires en validation), réel vs prédit, erreurs par tranche de prix et par ville, variables les plus déterminantes |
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

---

## Auteurs

| Auteur | Partie présentée en soutenance |
|---|---|
| **Joud Atallah** | contexte & cas Vieux Lyon, collecte multi-villes / multi-dates, prétraitement, analyse descriptive et temporelle, variables & valeurs aberrantes |
| **Walid Hdilou** | facteurs liés au prix, modélisation (régressions du cours, comparaison des modèles, Random Forest retenue), limites et démonstration de la Web App |

Support de soutenance : [`docs/presentation/Airbnb_Soutenance.html`](docs/presentation/Airbnb_Soutenance.html), à télécharger et à ouvrir dans un
navigateur (flèches du clavier pour changer de slide, `S` pour le sommaire, `F` pour le plein écran).

Données : [Inside Airbnb](https://insideairbnb.com/) — licence Creative Commons Attribution 4.0.
