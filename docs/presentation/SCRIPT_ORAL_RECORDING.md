# Script oral — Enregistrement vidéo « IA - AirBnB : Prédiction des Prix »

**Auteur : Joud Atallah** · Durée cible : **11 minutes** (présentation ≈ 8 min 30 + démo ≈ 2 min 30)

Conventions :
- Les lignes commençant par `>` sont **le texte à prononcer** (elles sont aussi copiées dans les
  notes du présentateur du PPTX par `build_slides.py`).
- *[ACTION]* = ce qu'il faut faire à l'écran à ce moment-là.
- Les durées sont indicatives ; parler posément, ~140 mots/minute.

---

## Préparation avant d'appuyer sur « Enregistrer »

1. Ouvrir un terminal à la racine du dépôt et activer l'environnement :
   `.venv\Scripts\activate`
2. Lancer la Web App **avant** l'enregistrement et l'ouvrir une première fois (la toute première
   visite après démarrage du serveur prend ~5 s, les suivantes < 1 s) :
   `streamlit run app/streamlit_app.py` → `http://localhost:8501`. Fenêtre en 1600 × 1000 environ,
   barre latérale ouverte.
3. Ouvrir dans des onglets / fenêtres prêts :
   - le dépôt dans VS Code (arborescence visible) ;
   - `notebooks/01_Projet_AirBnB_IA.ipynb` (déjà exécuté, positionné en haut) ;
   - `docs/presentation/Presentation_AirBnB_IA.pptx` en mode diaporama.
4. Fermer les notifications, mettre le zoom navigateur à 90 %, micro testé.

---

## Slide 1 — Titre (0:00 → 0:30)

> Bonjour, je suis Joud Atallah. Je vous présente mon projet de data science et d'intelligence artificielle : prédire le prix par nuit d'un logement Airbnb sur quatre territoires français, Bordeaux, Lyon, Paris et le Pays Basque.
> Le projet s'appuie sur près de quatre cent mille annonces publiques Inside Airbnb, couvre tous les snapshots disponibles, et aboutit à un modèle qui explique environ trois quarts de la variance des prix, intégré dans une application web.

## Slide 2 — Contexte & problématique (0:30 → 1:15)

> Le point de départ est un problème très concret : un hôte qui met un logement en ligne doit choisir son prix. Trop cher, il ne loue pas ; pas assez cher, il perd du revenu.
> L'objectif est donc d'estimer un juste prix, avec une fourchette, uniquement à partir des caractéristiques du logement.
> Je reprends le cas fil rouge du cours : un appartement entier au cœur du Vieux Lyon, quatre voyageurs, deux chambres, deux lits, une salle de bain, une note de 4,79 et 58 commentaires. La question est simple : quel prix par nuit lui conseiller ? On y répondra à la fin, en direct dans l'application.

## Slide 3 — Architecture & stack (1:15 → 1:50)

> Le projet suit un pipeline en cinq étapes : collecte, prétraitement, feature engineering, modélisation, puis restitution sous forme de notebook, d'application Streamlit, de slides et de tests.
> Point important de conception : toute la logique est dans le dossier src. Le notebook et l'application importent exactement le même code, ce qui garantit que le modèle démontré est celui qui a été évalué.
> Côté outils : Python, pandas, scikit-learn, LightGBM, Plotly, Streamlit et pytest. Les données brutes ne sont pas versionnées : elles se régénèrent avec le script de collecte.

## Slide 4 — Collecte automatisée (1:50 → 2:40)

> La collecte est entièrement automatisée. Le script lit la page Get the Data d'Inside Airbnb, récupère les liens visibles mais aussi les archives des tableaux dépliables, qui sont chargées dynamiquement par le site.
> On obtient seize fichiers : quatre villes fois quatre trimestres, de décembre 2025 à septembre 2026, soit environ quatre cent mille lignes. Paris représente à elle seule près de soixante-dix pour cent du volume.
> Le script est robuste : retries, écriture atomique, contrôle d'intégrité des archives, et un inventaire complet en JSON et en CSV.
> Deux découvertes en vérifiant les schémas : les fichiers passent de 85 à 90 colonnes en 2026, et surtout, le snapshot de décembre 2025 ne contient aucun prix. Il sert donc à l'analyse de l'offre, pas à l'entraînement.

## Slide 5 — Prétraitement (2:40 → 3:40)

> Le prétraitement suit les quatre étapes du cours.
> Sélection : on passe de 92 à 36 colonnes, en retirant les URLs, les identifiants de scraping, les textes libres, et les colonnes dérivées du prix qui provoqueraient une fuite de la cible.
> Doublons : il n'y a aucun doublon exact, mais un même logement apparaît jusqu'à quatre fois, une fois par trimestre. Pour l'analyse temporelle, je garde cet historique. Pour l'IA, je garde une seule ligne par logement, la plus récente. Sinon, le même appartement pourrait être à la fois dans le train et dans le test, et les scores seraient artificiellement gonflés.
> Valeurs manquantes : le prix n'est jamais imputé, c'est la cible. Les chambres, lits, salles de bain et notes sont imputés par la médiane de la ville et du type de logement.
> Typage enfin : les prix arrivent sous forme de texte, par exemple « dollar mille deux cent trente-quatre ». Une extraction naïve renvoie « un » ; mon nettoyage conserve correctement tous les prix supérieurs à mille euros.

## Slide 6 — Recodage & valeurs aberrantes (3:40 → 4:20)

> Côté recodage, j'extrais le nombre d'équipements et huit indicateurs comme le wifi, la climatisation ou la piscine, et je calcule la distance au centre-ville avec la formule de Haversine. Les variables catégorielles sont encodées dans un ColumnTransformer.
> Pour les valeurs aberrantes, les boxplots montrent des prix jusqu'à cent mille euros et des durées minimales absurdes. Je n'ai pas utilisé la règle de Tukey, qui couperait toute la partie haute légitime du marché parisien. J'ai retenu des bornes métier : entre 15 et 1 000 euros, ce qui retire moins de trois pour cent des logements.

## Slide 7 — Quatre marchés (4:20 → 4:55)

> L'analyse descriptive confirme que ce sont quatre marchés très différents. Au dernier trimestre, le prix médian est d'environ 110 euros à Lyon et à Bordeaux, 140 au Pays Basque, et plus de 210 à Paris.
> Les cartes, avec une échelle de couleur propre à chaque ville, montrent la même logique partout : les prix les plus élevés se concentrent dans les centres historiques et, au Pays Basque, sur la côte, autour de Biarritz.

## Slide 8 — Dynamique temporelle (4:55 → 5:30)

> Sur la dimension temporelle, Paris reste environ deux fois plus cher que Lyon et Bordeaux à chaque trimestre. Le Pays Basque montre la saisonnalité la plus marquée, avec un pic de prix l'été.
> Attention à un piège : le snapshot de mars 2026 est deux fois plus petit, Inside Airbnb n'ayant collecté qu'une partie des annonces. C'est pourquoi je compare des médianes et des taux, jamais des volumes bruts.

## Slide 9 — Déterminants du prix (5:30 → 6:05)

> Qu'est-ce qui fait le prix ? D'abord la localisation : le prix médian baisse nettement avec la distance au centre. Ensuite le standing, que le nombre d'équipements capture en partie. Et la capacité : chaque voyageur supplémentaire ajoute de 30 euros à Lyon à 60 euros à Paris.
> À l'inverse, la note globale n'explique presque rien : neuf annonces sur dix ont une note entre 4,6 et 5, elle ne discrimine donc pas les logements.

## Slide 10 — Régressions du cours (6:05 → 6:50)

> Passons à la modélisation, avec un découpage 80/20 stratifié par ville, sur des logements tous distincts.
> La régression linéaire simple sur le nombre de voyageurs donne un R² de 0,28 au global. La régression multiple du cours, qui ajoute la note et le nombre d'avis par mois, ne fait quasiment pas mieux : 0,29. C'est cohérent avec l'analyse : ces deux variables sont peu informatives.
> En revanche, la régression multiple enrichie, avec toutes les variables encodées et standardisées, monte à 0,62 : l'ajout de la localisation et du type de bien change tout.

## Slide 11 — Comparaison des modèles (6:50 → 7:35)

> J'ai ensuite comparé dix modèles sur exactement le même split : Ridge, Random Forest, HistGradientBoosting et LightGBM, en prédisant soit le prix, soit son logarithme.
> Les modèles d'arbres non linéaires réduisent l'erreur moyenne de 102 euros pour la régression simple à environ 52 euros.
> Mon critère de sélection est l'erreur absolue moyenne en euros, la plus parlante pour un hôte. Le modèle retenu est LightGBM entraîné sur le logarithme du prix : R² de 0,75 sur le test, erreur moyenne de 52 euros, et erreur relative médiane de 17,5 pour cent.

## Slide 12 — Diagnostic (7:35 → 8:05)

> Le diagnostic est sain : les erreurs relatives sont centrées sur zéro et symétriques, le modèle n'est pas biaisé. L'erreur augmente avec le prix, ce qui est classique ; c'est pourquoi la fourchette affichée est multiplicative, construite à partir des quantiles 10 et 90 pour cent du ratio entre prix réel et prix prédit sur le jeu de test.

## Slide 13 — Variables influentes (8:05 → 8:30)

> Les variables les plus influentes sont la capacité, le quartier, la durée minimale de séjour, puis les chambres et salles de bain. La durée minimale est une vraie découverte : les locations moyen terme, à trente nuits et plus, sont nettement moins chères par nuit.
> Par ville, Paris a la plus grosse erreur en euros, mais une erreur relative comparable aux autres.

## Slide 14 — Démonstration de la Web App (8:30 → 10:30)

> Je passe maintenant à la démonstration de l'application.

*[ACTION — guide de démo pas à pas, voir section suivante]*

## Slide 15 — Limites, perspectives & conclusion (10:30 → 11:15)

> Pour conclure : en partant des régressions du cours, on passe d'un R² de 0,28 à 0,75, grâce à la localisation et à des modèles non linéaires, avec un pipeline reproductible, testé et sans fuite de données.
> Le modèle a des limites : il ne voit ni les photos ni les descriptions, le prix affiché n'est pas le prix payé, et Paris pèse deux tiers des données.
> Les pistes d'amélioration sont claires : analyser les textes et les photos, exploiter le calendrier pour une tarification par date, et utiliser une régression quantile pour des fourchettes plus fines.
> Merci pour votre attention.

---

## Guide pas-à-pas de la démo live (≈ 2 min 30, pendant la slide 14)

| Temps | Écran | Action | Phrase clé |
|---|---|---|---|
| 0:00 | VS Code | Montrer l'arborescence : `src/`, `notebooks/`, `app/`, `tests/`, `docs/`. Ouvrir `src/preprocessing.py` sur `clean_price`. | « Voici le nettoyage du prix : on retire le dollar, les virgules et les espaces, sans jamais tronquer. » |
| 0:20 | Terminal | `git log --oneline` puis `pytest -q` (résultat : tous les tests passent). | « Le dépôt est propre et les tests passent. » |
| 0:35 | Notebook | Défiler rapidement : sommaire → chapitre 3d (démo de troncature) → tableau comparatif 7c. | « Le notebook est exécuté de bout en bout, chapitre par chapitre. » |
| 0:55 | Web App — bannière | Montrer la bannière (397 647 annonces, 4 villes, 4 trimestres) et les 5 onglets. | « L'application reprend tout le projet en cinq onglets. » |
| 1:00 | Simulateur | Scénario par défaut « Cas du cours — Cœur Vieux Lyon ». Lire la carte de prix et le badge de confiance. | « Pour le Vieux Lyon, le modèle conseille environ 171 euros, avec une fourchette de 125 à 246 euros, et une confiance élevée : plus de 500 annonces comparables dans le quartier. » |
| 1:15 | Simulateur | Pointer la jauge puis la cascade « Pourquoi ce prix ? ». | « Le logement type à Lyon vaut 129 euros ; ce qui fait monter le prix ici, c'est surtout la capacité, plus 60 euros. Les cinq vrais logements voisins juste en dessous montrent la dispersion du marché. » |
| 1:35 | Barre latérale | Cliquer le scénario **Pays Basque — Villa Biarritz**, puis **Paris — Studio Marais**. | « En un clic je change de cas : une villa avec piscine à Biarritz, puis un studio dans le Marais ; tout se recalcule instantanément. » |
| 1:55 | Observatoire | Ouvrir l'onglet, montrer les KPIs, choisir « Zoom sur : Pays Basque » sur la carte, puis le top 10 des quartiers. | « L'observatoire compare les quatre marchés ; la carte se recentre automatiquement sur la ville choisie. » |
| 2:10 | Dynamique temporelle | Montrer les courbes et la note méthodologique. | « Seul le Pays Basque monte nettement avant l'été ; le snapshot de décembre n'a pas de prix, ce qui est expliqué ici. » |
| 2:20 | Laboratoire / Méthodologie | Laboratoire : barres R²/MAE et réel vs prédit ; Méthodologie : schéma du pipeline. | « Et ces deux derniers onglets documentent la performance et toute la chaîne de traitement. » |
| 2:30 | Retour au diaporama | Slide 15. | — |

**Plan B** si l'application ne répond pas : montrer la capture `docs/figures/app_simulateur.png`
(slide 14) et la cellule « Prédictions concrètes » du notebook, qui affiche les mêmes chiffres.
