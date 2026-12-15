# Projet Big Data — Prédiction du trafic urbain avec PySpark

**Jeu de données :** Metro Interstate Traffic Volume (UCI, ID 492)  
**Réalisé par :** Nouha Briki et Nouha Benkhelil  
**Date de remise :** 16 décembre 2026

## Résumé

Ce projet prédit le volume horaire de trafic sur l’autoroute I-94, dans la zone Minneapolis–Saint Paul, et identifie le niveau de congestion. La solution s’appuie sur PySpark pour le traitement des données, Spark MLlib pour l’apprentissage et Spark Structured Streaming pour simuler une arrivée continue de nouvelles observations. Deux tâches sont réalisées : la régression de `traffic_volume` (véhicules/heure) et la classification de la congestion en quatre classes.

Après contrôle qualité, le jeu de données contient 48 177 observations sans valeur manquante ni doublon exact. Une séparation chronologique est utilisée afin d’évaluer le modèle sur le futur, sans fuite d’information. La forêt aléatoire est le meilleur modèle. Avec les variables historiques, elle atteint un RMSE de **282,51 véhicules/heure**, un MAE de **179,27** et un R² de **0,9794**. Sans variables historiques, variante utilisable en streaming, elle atteint un RMSE de **527,86** et un R² de **0,9280**. La classification obtient une accuracy de **85,76 %** et un F1-score pondéré de **85,81 %**. Enfin, 41 micro-lots CSV sont traités par le pipeline de streaming et les prédictions sont écrites en JSON avec checkpoint.

**Mots-clés :** Big Data, PySpark, Spark MLlib, Structured Streaming, trafic, régression, classification.

## 1. Introduction et problématique

La congestion routière a des effets directs sur le temps de trajet, la consommation d’énergie et les émissions. Prévoir le trafic permet de mieux informer les usagers et de soutenir la planification des déplacements.

La problématique est la suivante : **comment exploiter les observations historiques de trafic, de météo et de calendrier afin de prévoir le volume de trafic horaire et de déterminer le niveau de congestion, tout en conservant une chaîne utilisable sur des données arrivant en continu ?**

Les objectifs sont de construire un pipeline reproductible avec PySpark, comparer plusieurs modèles, préserver l’ordre temporel à l’évaluation, simuler le streaming et présenter les résultats dans une interface Streamlit.

## 2. Données et analyse exploratoire

### 2.1 Source et variables

Le jeu de données utilisé est **Metro Interstate Traffic Volume** du UCI Machine Learning Repository (ID 492). Il décrit le trafic horaire sur l’I-94, entre Minneapolis et Saint Paul, du **2 octobre 2012 à 15:00** au **1er octobre 2018 à 05:00**.

| Type | Variables |
|---|---|
| Cible de régression | `traffic_volume` : nombre de véhicules par heure |
| Météo numérique | `temp`, `rain_1h`, `snow_1h`, `clouds_all` |
| Météo catégorielle | `weather_main`, `weather_description` |
| Calendrier | `date_time`, `holiday` |

Les données sont lues avec un schéma Spark explicite. La conversion de `date_time` en `timestamp` est effectuée dès le chargement.

### 2.2 Qualité des données

Le profil produit automatiquement par le pipeline indique 48 177 lignes, 11 colonnes après enrichissement et aucune valeur manquante. Aucun doublon exact n’est détecté. Les opérations suivantes restent appliquées afin de garantir la robustesse de la chaîne : suppression des doublons batch, retrait des lignes incomplètes et filtrage des valeurs physiquement incohérentes (trafic négatif, température hors [180 K ; 340 K], précipitations négatives ou couverture nuageuse hors [0 ; 100]). La température est convertie de Kelvin vers Celsius.

| Indicateur | Température (K) | Pluie 1 h | Nuages (%) | Trafic (véh./h) |
|---|---:|---:|---:|---:|
| Moyenne | 281,26 | 0,33 | 49,38 | 3 260,02 |
| Médiane | 282,45 | 0,00 | 64,00 | 3 379 |
| Minimum | 243,39 | 0,00 | 0 | 0 |
| Maximum | 310,07 | 9 831,30 | 100 | 7 280 |

La variable de pluie est très asymétrique : la médiane est nulle alors que quelques épisodes extrêmes augmentent la moyenne. Le trafic est très variable (écart-type de 1 986,85 véhicules/heure), ce qui justifie l’emploi des métriques MAE et RMSE.

### 2.3 Exploration

Six figures sont générées dans `reports/figures/` : distribution du trafic, moyenne par heure, par jour, par mois, selon la météo et matrice de corrélation. Elles mettent en évidence les variations temporelles et motivent l’ajout de variables de calendrier et de représentations cycliques.

## 3. Approche proposée

L’architecture générale est :

```text
CSV UCI → Bronze (Parquet brut typé) → Silver (nettoyage)
      → Gold (variables calendrier / lags)
      → split chronologique → entraînement Spark MLlib → modèles sauvegardés
      → simulation de fichiers → Structured Streaming → prédictions JSON
      → interface Streamlit
```

Le projet utilise Python, PySpark 3.5.8, Pandas pour écrire les petits lots de simulation, Matplotlib/Seaborn pour l’exploration et Streamlit pour la consultation. Les transformations et prédictions principales sont faites par Spark.

Les données suivent une **architecture Medallion**. Chaque couche est écrite en Parquet dans `data/processed/`, puis relue depuis le disque par l’étape suivante :

| Couche | Dossier | Contenu | Utilisée par |
|---|---|---|---|
| Bronze | `bronze/traffic` | CSV chargé avec un schéma explicite, sans modification | couche Silver |
| Silver | `silver/traffic` | données nettoyées : doublons, valeurs manquantes et valeurs impossibles retirés | exploration, couche Gold |
| Gold | `gold/traffic_features` | variables calendrier et cycliques | régression sans lags, classification, simulation du flux |
| Gold | `gold/traffic_features_lags` | retards 1 h, 24 h, 168 h et moyenne glissante | régression avec lags |

Cette séparation rend chaque étape traçable et permet de repartir d’une couche sans recalculer les précédentes. L’exécution peut être suivie dans la Spark UI (`http://localhost:4040`).

### 3.1 Feature engineering

À partir de l’horodatage sont créés : l’heure, le jour de semaine, le mois, les indicateurs de week-end, jour férié et heure de pointe (7–9 h ou 16–18 h). L’heure et le mois sont encodés avec sinus et cosinus, ce qui préserve la proximité entre 23 h et 0 h, ainsi qu’entre décembre et janvier.

La version batch ajoute `lag_1h`, `lag_24h`, `lag_168h` et la moyenne des 24 observations précédentes. Ces variables sont calculées avec des fenêtres Spark strictement ordonnées : une observation ne consulte que le passé. Deux variantes sont ainsi conservées.

| Variante | Variables | Finalité |
|---|---|---|
| Avec lags | météo, calendrier, retards et moyenne historique | meilleure précision batch |
| Sans lags | météo et calendrier | modèle adapté au streaming |

La version de flux n’emploie pas les lags, car ils exigent une gestion d’état fiable des observations antérieures en production. Le compromis précision–déploiement est donc explicite.

### 3.2 Pipelines MLlib

Les variables catégorielles (`holiday`, `weather_main`, `weather_description`) sont indexées puis encodées en one-hot. Les variables numériques sont assemblées et standardisées. Ces étapes et l’estimateur sont encapsulés dans un `Pipeline` Spark ; les transformations appliquées à l’inférence sont donc identiques à celles de l’entraînement. Les catégories inconnues sont conservées avec `handleInvalid="keep"`.

### 3.3 Évaluation temporelle et prévention de la fuite

Les données ne sont jamais partagées aléatoirement. Un découpage chronologique réserve les 20 % les plus récents au test. Les 80 % antérieurs sont séparés chronologiquement en entraînement et validation (80 % / 20 %). Le meilleur algorithme est choisi en validation, puis réentraîné sur toute la période de développement avant la seule évaluation finale sur le futur tenu à l’écart.

Pour la classification, les seuils sont calculés uniquement sur les données d’entraînement :

| Classe | Règle |
|---|---|
| Faible | volume ≤ 1 150 |
| Modéré | 1 150 < volume ≤ 3 303 |
| Élevé | 3 303 < volume ≤ 4 906 |
| Congestionné | volume > 4 906 |

La cible `traffic_volume` n’est jamais une variable d’entrée du classifieur ; elle sert seulement à construire le label.

## 4. Expérimentations

En régression, les modèles comparés sont une régression linéaire régularisée, un arbre de décision, une forêt aléatoire et un Gradient-Boosted Trees. Une baseline par moyenne globale est calculée ; la variante avec lags ajoute une baseline saisonnière fondée sur `lag_168h`. Les paramètres sont volontairement raisonnables pour une exécution locale : arbre de profondeur 8, forêt de 40 arbres de profondeur 10 et GBT de 40 itérations. La graine est fixée à 42.

En classification, une régression logistique multinomiale et une forêt aléatoire de 80 arbres, profondeur 12, sont évaluées. Les métriques de régression sont le RMSE, le MAE et le R². Pour la classification, les métriques sont l’accuracy, le F1 pondéré et les scores par classe.

## 5. Résultats et discussion

### 5.1 Régression avec lags

Cette variante comporte 38 402 observations de développement et 9 607 observations de test. Les résultats de validation sont :

| Modèle | RMSE | MAE | R² |
|---|---:|---:|---:|
| Baseline moyenne | 2 012,27 | 1 770,74 | -0,0079 |
| Baseline saisonnière | 2 905,20 | 2 364,47 | -1,1008 |
| Régression linéaire | 644,15 | 459,09 | 0,8967 |
| Arbre de décision | 308,25 | 201,62 | 0,9763 |
| **Forêt aléatoire** | **272,18** | **173,01** | **0,9816** |
| GBT | 291,71 | 196,20 | 0,9788 |

La forêt aléatoire est sélectionnée. Sur le test futur, elle obtient **RMSE = 282,51**, **MAE = 179,27** et **R² = 0,9794**. Les modèles non linéaires dépassent largement la régression linéaire : les interactions entre calendrier, météo et historique du trafic sont donc importantes. L’écart faible entre validation et test suggère une généralisation satisfaisante dans la période étudiée.

### 5.2 Régression sans lags, compatible streaming

La variante streaming comporte 38 536 observations de développement et 9 641 de test.

| Modèle | RMSE validation | MAE validation | R² validation |
|---|---:|---:|---:|
| Baseline moyenne | 2 012,42 | 1 770,98 | -0,0082 |
| Régression linéaire | 959,26 | 711,62 | 0,7709 |
| Arbre de décision | 395,63 | 241,15 | 0,9610 |
| **Forêt aléatoire** | **381,50** | **233,23** | **0,9638** |
| GBT | 381,95 | 240,38 | 0,9637 |

La forêt aléatoire est également sélectionnée. Sur le test, elle atteint **RMSE = 527,86**, **MAE = 295,39** et **R² = 0,9280**. La dégradation par rapport à la version avec lags est attendue : les volumes antérieurs ne sont plus disponibles. Malgré cela, le modèle reste utile lorsque seules la météo et les variables calendaires sont connues au moment de la prédiction.

### 5.3 Classification de la congestion

| Modèle | Accuracy validation | F1 pondéré validation |
|---|---:|---:|
| Régression logistique | 68,37 % | 67,19 % |
| **Forêt aléatoire** | **88,73 %** | **88,64 %** |

Sur les 9 641 observations de test, la forêt aléatoire atteint **85,76 % d’accuracy** et **85,81 % de F1 pondéré**.

| Classe | Support | Précision | Rappel | F1 |
|---|---:|---:|---:|---:|
| Faible | 2 342 | 97,35 % | 91,12 % | 94,13 % |
| Modéré | 2 384 | 84,35 % | 86,58 % | 85,45 % |
| Élevé | 2 490 | 79,49 % | 77,83 % | 78,65 % |
| Congestionné | 2 425 | 83,15 % | 87,92 % | 85,47 % |

La classe faible est la mieux reconnue. La classe élevée est la plus difficile : 203 cas sont prédits modérés et 368 congestionnés. Ces confusions entre classes adjacentes sont cohérentes avec une catégorisation par seuils numériques.

### 5.4 Streaming simulé

Le jeu de test chronologique est découpé en lots de 240 observations, soit **41 fichiers CSV**. Structured Streaming lit au plus un fichier par micro-lot (`maxFilesPerTrigger=1`), applique nettoyage et variables calendaires, recharge les modèles puis écrit les prédictions dans `reports/results/stream_predictions/` au format JSON. Des checkpoints sont définis pour les prédictions et les agrégations. Une agrégation horaire par classe prédite est exécutée avec un watermark de deux heures. Le déclencheur `availableNow` traite les fichiers disponibles puis arrête automatiquement la démonstration.

## 6. Reproductibilité et exécution

Le code est modulaire : chargement (`data_loader.py`), nettoyage (`preprocessing.py`), variables (`features.py`), exploration (`eda.py`), entraînement (`train_regression.py`, `train_classification.py`), simulation (`simulate_stream.py`), streaming (`streaming_app.py`) et interface (`app.py`). Deux tests vérifient la conversion de température, les variables calendaires et l’écriture/relecture d’une couche Medallion.

Prérequis : Python 3.11, Java 11 recommandé et les dépendances de `requirements.txt`. Les binaires Hadoop Windows sont inclus dans `tools/hadoop/`.

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python -m pip install -r requirements.txt
.\scripts\run_all.ps1
.\.venv311\Scripts\streamlit run app.py
python -m pytest -q
```

Les métriques sont sauvegardées dans `reports/results/*.json`, ce qui rend les chiffres présentés dans ce rapport vérifiables.

## 7. Limites

- Les données concernent une seule autoroute et une seule région ; la généralisation à toutes les villes est limitée.
- La période étudiée est historique (2012–2018) et la granularité est horaire.
- Les accidents, travaux, évènements locaux, vacances scolaires et informations détaillées sur le réseau routier ne sont pas disponibles.
- Le streaming est simulé par fichiers locaux et non alimenté par une source temps réel opérationnelle.
- Les lags offrent la meilleure précision, mais leur usage en temps réel demanderait une gestion d’état et de l’ordre des évènements.

## 8. Perspectives d’amélioration

Les suites possibles sont : connecter le pipeline à Kafka ou à une API routière ; ajouter incidents, travaux, évènements et prévisions météo ; mettre en place des lags avec état dans le flux ; comparer avec SARIMAX, Prophet ou des réseaux récurrents ; appliquer une validation glissante et une recherche d’hyperparamètres plus poussée ; suivre les expériences et la dérive avec MLflow ; déployer la solution sur une infrastructure distribuée et mesurer latence et débit.

## 9. Conclusion

Ce projet montre qu’une chaîne Big Data PySpark peut traiter, entraîner et servir des prédictions de trafic de manière reproductible. La séparation chronologique, l’exclusion de la cible des variables de classification et la distinction entre modèles batch et streaming rendent l’évaluation plus crédible.

La forêt aléatoire est le meilleur modèle dans les expériences réalisées. Les variables historiques améliorent fortement la précision : le RMSE passe de 527,86 à 282,51 véhicules/heure. La variante sans lags reste néanmoins appropriée au traitement en flux et la classification fournit un niveau de congestion directement interprétable.

## Références

1. UCI Machine Learning Repository, *Metro Interstate Traffic Volume*, ID 492.
2. Apache Spark, documentation de Spark SQL, MLlib et Structured Streaming.
3. Documentation PySpark 3.5.
