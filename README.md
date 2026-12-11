# Prédiction des résultats de matchs internationaux de football

Analyse de plus de 50 000 matchs internationaux (1872 à 2026) et modèle de Machine Learning qui prédit l'issue d'un match :
victoire de l'équipe à domicile (**H**), match nul (**D**) ou victoire de l'équipe à l'extérieur (**A**).

Le projet couvre tout le sujet du test technique : exploration, nettoyage, analyse statistique, feature engineering sans fuite de données,
comparaison de modèles, optimisation et interprétation, ainsi que les bonus (pipeline automatisé, base PostgreSQL/SQLite, API FastAPI,
dashboard Streamlit, Docker et tests).

Données : [International football results from 1872 to 2026](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017), Mart Jürisoo, licence CC0.

## Sommaire

- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Démarche](#démarche)
- [Résultats](#résultats)
- [Dashboard](#dashboard)
- [API](#api)
- [Limites et pistes d'amélioration](#limites-et-pistes-damélioration)
- [Auteur](#auteur)

## Structure du projet

```
football-match-prediction/
├── data/
│   ├── raw/                  # CSV Kaggle (results, goalscorers, shootouts, former_names)
│   └── processed/            # matchs nettoyés, matchs à venir (+ features.csv généré)
├── notebooks/
│   ├── 01_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_analysis.ipynb
│   └── 04_machine_learning.ipynb
├── src/
│   ├── preprocessing.py      # nettoyage, noms d'équipes, colonnes result / total_goals
│   ├── features.py           # variables d'avant-match (Elo, forme, H2H...) et découpage temporel
│   ├── models.py             # pipelines scikit-learn, espaces de recherche, sauvegarde
│   ├── evaluation.py         # métriques, matrices de confusion, importance des variables
│   ├── predict.py            # prédiction d'un match à partir de l'historique antérieur
│   └── db.py                 # connexion PostgreSQL / SQLite
├── models/                   # best_model.joblib + best_model_metadata.json
├── api/main.py               # API FastAPI
├── app/                      # dashboard Streamlit (streamlit_app.py + views/)
├── sql/queries.sql           # requêtes d'exploitation commentées
├── scripts/
│   ├── download_data.py      # téléchargement Kaggle
│   ├── run_pipeline.py       # nettoyage -> features -> entraînement -> évaluation -> sauvegarde
│   └── load_db.py            # chargement de la base
├── tests/                    # tests pytest
├── reports/                  # figures, captures du dashboard, métriques
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── requirements.txt
```

La logique est dans `src/` ; les notebooks, le pipeline, l'API et le dashboard l'importent, ce qui garantit que tout le monde utilise exactement
le même nettoyage et les mêmes variables.

## Installation

### Avec un environnement virtuel (Python 3.10+, testé avec 3.12)

```bash
git clone https://github.com/AdnaneEDr/football-match-prediction.git
cd football-match-prediction
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

### Avec Docker

```bash
docker compose up --build
```

Trois services démarrent :

| Service | Rôle | Adresse |
|---|---|---|
| `postgres` | base PostgreSQL 16 (matchs nettoyés, features, buteurs, tirs au but) | interne au réseau Docker |
| `api` | charge la base au premier démarrage puis sert l'API | http://localhost:8000/docs |
| `dashboard` | dashboard Streamlit, qui interroge l'API pour les prédictions | http://localhost:8501 |

Pour lancer les requêtes SQL sur la base Docker :

```bash
docker compose exec -T postgres psql -U football -d football < sql/queries.sql
```

Pour tout arrêter : `docker compose down` (ajouter `-v` pour supprimer aussi le volume de la base).

## Utilisation

Toutes les commandes se lancent depuis la racine du projet, environnement activé. Le `Makefile` propose les mêmes raccourcis (`make pipeline`, `make test`...).

| Étape | Commande |
|---|---|
| Télécharger les données (jeton Kaggle requis dans `~/.kaggle/`) | `python scripts/download_data.py` |
| Pipeline complet (nettoyage, features, entraînement, évaluation, sauvegarde) | `python scripts/run_pipeline.py` |
| Notebooks | `jupyter notebook notebooks/` |
| Réexécuter tous les notebooks | `make notebooks` |
| Charger la base (SQLite `data/football.db` par défaut, PostgreSQL si `DATABASE_URL` est défini) | `python scripts/load_db.py --force` |
| API | `uvicorn api.main:app --reload` |
| Dashboard | `streamlit run app/streamlit_app.py` |
| Tests | `pytest` |

Les CSV bruts et le modèle entraîné sont versionnés : l'API et le dashboard fonctionnent directement après l'installation,
sans téléchargement ni entraînement. Le pipeline complet prend environ 10 minutes (seed fixée à 42, résultats reproductibles).

## Démarche

### 1. Exploration (`01_exploration.ipynb`)

50 093 matchs, 337 équipes, 227 compétitions, de novembre 1872 à novembre 2026. Aucune valeur manquante dans cette version du fichier.
Le volume explose après 1990 (record de 1 231 matchs en 2024) et les amicaux représentent 36,5 % des matchs.

### 2. Nettoyage (`02_preprocessing.ipynb`, `src/preprocessing.py`)

| Point | Décision |
|---|---|
| Types | `date` en datetime, `neutral` en booléen, scores en entiers |
| Matchs sans score | mis de côté dans `upcoming_matches.csv` (exemples de prédiction), jamais utilisés pour l'entraînement ; aucun dans cette version |
| Doublons | aucun doublon exact ; un match saisi deux fois avec des scores inversés (Tahiti - Nouvelle-Calédonie, 1974) est retiré |
| Scores aberrants | règle IQR explicite (`total_goals > Q3 + 3 × IQR = 13`) : 89 matchs **marqués** mais **conservés**, car ce sont de vrais résultats (Australie 31-0 Samoa américaines) |
| Anciens noms | `former_names.csv` appliqué uniquement pendant la période de validité de chaque nom ; les équipes portaient déjà leur nom actuel, mais 877 valeurs de `country` (Zaïre, Union soviétique...) sont harmonisées, ce qui corrige la variable « joue dans son pays » |
| Cibles | `result` (H/D/A), `total_goals`, `goal_diff` |

### 3. Analyse (`03_analysis.ipynb`)

- 2,94 buts par match en moyenne (plus de 4 avant 1960, environ 2,75 depuis 1990).
- Avantage du terrain net : 50,8 % de victoires à domicile contre 44,1 % sur terrain neutre (khi-deux, p ≈ 1e-56).
- Répartition globale : 49,0 % H, 22,7 % D, 28,3 % A. Les nuls ont augmenté au fil du temps.
- Brésil (676 victoires, 63,5 %), Angleterre, Allemagne et Argentine dominent l'historique.
- L'écart Elo d'avant-match est la variable la plus corrélée à l'écart de buts final (0,56).

### 4. Features sans fuite de données (`src/features.py`)

Chaque variable d'un match est calculée **uniquement avec les matchs strictement antérieurs**. Les matchs sont traités jour par jour :
les variables de tous les matchs d'une journée sont calculées avant de mettre à jour l'historique avec leurs résultats,
donc deux matchs joués le même jour ne se voient pas. Les scores, `total_goals` et `result` ne sont jamais des variables explicatives.

Variables : Elo calculé match par match (valeur d'avant-match, K selon la compétition, avantage du terrain), forme sur les 10 derniers matchs
(victoires, nuls, défaites, points), buts marqués et encaissés en moyenne, différences domicile − extérieur, expérience (matchs déjà joués),
jours de repos, confrontations directes, terrain neutre, équipe qui joue dans son pays, type et importance de la compétition.

Les tests `tests/test_features.py` prouvent l'absence de fuite : modifier le score d'un match ne change ni ses propres variables,
ni celles des matchs antérieurs ou du même jour.

### 5. Modélisation (`04_machine_learning.ipynb`, `src/models.py`)

- Découpage chronologique : entraînement 1990-2018, validation 2019-2021, test 2022-2026. Les variables sont calculées sur tout l'historique
  depuis 1872 (pour que l'Elo se stabilise), mais le modèle n'apprend que sur le football moderne, plus homogène.
- Pipelines scikit-learn : `ColumnTransformer` (imputation médiane + standardisation, one-hot sur le type de compétition) + modèle.
- Modèles : régression logistique, arbre de décision, random forest, gradient boosting (`HistGradientBoostingClassifier`),
  comparés à deux baselines (toujours H, et une règle basée sur l'Elo).
- Validation croisée `TimeSeriesSplit` (5 plis) et `RandomizedSearchCV` sur la log loss, `class_weight` inclus dans la recherche.
- Le meilleur modèle sur la validation est réentraîné sur 1990-2021, évalué une seule fois sur le test, puis sauvegardé.

## Résultats

### Comparaison des modèles sur le test (2022 à novembre 2026, 5 246 matchs jamais vus)

| Modèle | Accuracy | Précision macro | Rappel macro | F1 macro | Log loss | F1 nul |
|---|---|---|---|---|---|---|
| Baseline : toujours H | 0,478 | 0,159 | 0,333 | 0,216 | 1,050 | 0,000 |
| Baseline : Elo | 0,605 | 0,396 | 0,505 | 0,443 | 0,892 | 0,000 |
| Arbre de décision (optimisé) | 0,604 | 0,397 | 0,501 | 0,441 | 0,887 | 0,000 |
| Gradient Boosting (optimisé) | 0,605 | 0,492 | 0,505 | 0,452 | 0,870 | 0,029 |
| Random Forest | 0,609 | 0,550 | 0,508 | 0,455 | 0,869 | 0,028 |
| **Régression logistique (modèle retenu)** | **0,606** | **0,514** | **0,508** | **0,460** | **0,867** | **0,050** |

Le modèle est choisi sur la période de validation (2019-2021), pas sur le test. La régression logistique y avait la meilleure log loss (0,826).
Tous les modèles battent nettement la baseline « toujours H » ; face à l'Elo, le gain porte surtout sur la qualité des probabilités (log loss 0,867 contre 0,892),
ce qui est ce qui compte pour l'API.

### Avant / après optimisation (validation 2019-2021, log loss)

| Modèle | Par défaut | Optimisé (RandomizedSearchCV + TimeSeriesSplit) |
|---|---|---|
| Régression logistique | 0,826 | 0,827 |
| Random Forest | 0,834 | 0,835 |
| Gradient Boosting | 0,842 | 0,836 |
| Arbre de décision | 0,856 | 0,845 |

L'optimisation aide surtout les modèles qui sur-apprennent facilement (arbre, boosting) en les régularisant davantage.

### La classe la plus difficile : le match nul

| | Accuracy | F1 macro | Log loss | Rappel H | Rappel D | Rappel A |
|---|---|---|---|---|---|---|
| Régression logistique | 0,622 | 0,474 | 0,826 | 0,885 | 0,031 | 0,642 |
| Régression logistique, `class_weight="balanced"` | 0,597 | 0,553 | 0,855 | 0,689 | 0,319 | 0,658 |

Le nul n'est presque jamais l'issue la plus probable, même entre deux équipes de même niveau (environ 29 % de nuls contre 35 % pour chaque victoire).
Pondérer les classes fait passer son rappel de 3 % à 32 %, mais dégrade les probabilités : le modèle sauvegardé reste non pondéré.

### Graphiques

| | |
|---|---|
| ![Comparaison](reports/figures/04_comparaison_modeles.png) | ![Matrice de confusion](reports/figures/04_confusion_test.png) |
| ![Importance des variables](reports/figures/04_importance_variables.png) | ![Calibration](reports/figures/04_calibration.png) |
| ![Évolution des buts](reports/figures/03_evolution_buts.png) | ![Domicile ou neutre](reports/figures/03_domicile_vs_neutre.png) |

- L'écart Elo d'avant-match est de loin la variable la plus utile (permutation importance), devant les confrontations directes et les buts encaissés récemment.
- Les probabilités sont bien calibrées : quand le modèle annonce 60 %, l'événement se produit environ 60 % du temps.
- Sur la Coupe du monde 2026 (104 matchs du test), le modèle obtient 68,3 % de bonnes réponses.

Tous les graphiques sont dans `reports/figures/`, les tableaux de métriques dans `reports/` et les métadonnées du modèle dans `models/best_model_metadata.json`.

## Dashboard

```bash
streamlit run app/streamlit_app.py
```

- **Accueil** : présentation du projet, accès direct aux trois pages, chiffres clés et source des données.
- **Équipe** : bilan d'une sélection (matchs, victoires, nuls, défaites, buts), évolution dans le temps, détail par compétition et par terrain, derniers matchs ; filtres par période et par compétition.
- **Comparaison** : jusqu'à cinq équipes côte à côte, évolution du pourcentage de victoires et confrontations directes.
- **Prédiction** : deux équipes, la compétition, le terrain et la date, puis les probabilités de victoire, de nul et de défaite. En local le modèle sauvegardé est utilisé directement ; dans Docker, le dashboard interroge l'API.

Sous chaque graphique, un bouton « Télécharger le graphique (PNG) » exporte le graphique affiché, avec les filtres en cours
(export via `kaleido` 0.2.1, qui fonctionne aussi dans l'image Docker sans navigateur à installer).

| Équipe | Comparaison |
|---|---|
| ![Équipe](reports/screenshots/equipe_desktop.png) | ![Comparaison](reports/screenshots/comparaison_desktop.png) |
| **Prédiction** | **Accueil** |
| ![Prédiction](reports/screenshots/prediction_desktop.png) | ![Accueil](reports/screenshots/accueil_desktop.png) |

Les captures en largeur tablette (820 px) sont aussi dans `reports/screenshots/`.

## API

```bash
uvicorn api.main:app --reload
```

| Méthode | Route | Description |
|---|---|---|
| GET | `/health` | état du service, modèle chargé, date du dernier match connu |
| GET | `/teams` | liste des 337 équipes connues |
| POST | `/predict` | probabilités H/D/A pour un match |

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"home_team": "Morocco", "away_team": "France", "date": "2027-03-26", "neutral": false, "tournament": "Friendly"}'
```

```json
{
  "home_team": "Morocco",
  "away_team": "France",
  "date": "2027-03-26",
  "probabilities": {"home_win": 0.2751, "draw": 0.3413, "away_win": 0.3836},
  "prediction": "away_win",
  "model": "Logistic Regression",
  "features": {"home_elo": 2028.16, "away_elo": 2141.12, "...": "..."}
}
```

Les variables sont recalculées à partir des seuls matchs joués avant la date demandée : on peut donc aussi « rejouer » un match passé.
Les erreurs sont explicites : équipe inconnue → `404` avec un message qui renvoie vers `/teams` ; deux fois la même équipe, date invalide
ou champ manquant → `422` (validation Pydantic). La documentation interactive est sur http://localhost:8000/docs.

## Tests

```bash
pytest
```

31 tests, répartis en quatre fichiers :

- `test_preprocessing.py` : colonnes `result`, `total_goals`, conversion des types, harmonisation des noms selon la période de validité, doublons, matchs sans score, scores extrêmes conservés ;
- `test_features.py` : valeurs de forme, de buts et de repos calculées à la main, et surtout l'**absence de fuite** : modifier le score d'un match ne change ni ses variables ni celles des matchs antérieurs, deux matchs du même jour ne se voient pas, une équipe qui joue deux fois le même jour non plus, et le découpage chronologique ne se chevauche pas ;
- `test_api.py` : `/health`, `/teams`, `/predict` (probabilités qui somment à 1, effet du terrain neutre, prédiction dans le passé sans historique), erreurs 404 et 422 ;
- `test_model.py` : chargement du modèle, métadonnées, probabilités valides, robustesse à un historique manquant.

## Limites et pistes d'amélioration

- **Un plafond de performance assez bas** : environ 61 % d'accuracy, à peine plus que l'Elo seul. Le football international est très aléatoire et chaque équipe joue peu de matchs par an.
- **Le nul n'est quasiment jamais prédit** (rappel de 2,7 % sur le test) ; `class_weight="balanced"` l'améliore au prix de probabilités moins fiables.
- **Information absente** : compositions, blessures, cotes, classement FIFA, enjeu exact du match.
- **Tirs au but** : un match gagné aux tirs au but est compté comme un nul (le score officiel est celui de la fin de la prolongation).
- **Équipes avec peu d'historique** : l'Elo démarre à 1 500 et la forme est imputée, les prédictions sont moins fiables.
- **Dérive temporelle** : la log loss passe de 0,826 (validation) à 0,867 (test) ; il faudrait réentraîner régulièrement (`python scripts/run_pipeline.py`).
- **Pas de match à venir dans les données** : la version téléchargée s'arrête au 17 novembre 2026 et ne contient aucun match sans score ; les exemples de prédiction utilisent donc des matchs réels de la période de test, l'API et le dashboard permettant de prédire n'importe quelle affiche future.

Pistes : modèle de Poisson sur les scores, ajout des cotes ou du classement FIFA, pondération des matchs récents, seuil de décision spécifique pour le nul.

## Auteur

Adnane Edrissi, élève ingénieur en 3e année du cycle d'ingénieur en Informatique et Réseaux, spécialité Intelligence Artificielle
et Data Science, EMSI Tanger · [github.com/AdnaneEDr](https://github.com/AdnaneEDr)
