# Compréhension du code

## src/config.py
- Rôle: chemins (dont `BRONZE_DIR`, `SILVER_DIR`, `GOLD_DIR` de l'architecture Medallion), graines, fraction de test et listes de variables.
- Entrée: emplacement du projet.
- Sortie: constantes utilisées par tous les modules.
- À expliquer: centralisation des paramètres et absence de chemins absolus aux données.

## src/data_loader.py
- Rôle: session Spark, schéma explicite et chargement UCI.
- Entrées: chemin CSV et nom d'application.
- Sorties: DataFrame Spark.
- Points: Java 11, Winutils Windows, schéma explicite, qualité des données, Spark UI activée sur le port 4040.

## src/run_pipeline.py
- Rôle: point d'entrée batch qui enchaîne les couches Medallion puis l'entraînement.
- `write_layer`: écrit un DataFrame en Parquet puis le relit, pour que l'étape suivante parte du disque.
- Flux: CSV -> Bronze (`bronze/traffic`) -> Silver (`silver/traffic`, nettoyé) -> Gold (`gold/traffic_features`, `gold/traffic_features_lags`) -> modèles, simulation du flux et `run_summary.json`.

## src/preprocessing.py
- Rôle: doublons, valeurs aberrantes, valeurs manquantes et Kelvin vers Celsius.
- Entrée: DataFrame brut ou streaming.
- Sortie: DataFrame nettoyé avec `temp_c` et `event_time` streaming.
- Point important: streaming ne déduplique pas globalement, car cela exigerait un état illimité.

## src/features.py
- Rôle: variables calendaires, cycliques et historiques.
- Entrées: DataFrame nettoyé.
- Sorties: variables `hour`, `month`, indicateurs de week-end, lags et moyenne mobile.
- Point important: les lags sont calculés avec une fenêtre temporelle strictement historique.

## src/train_regression.py
- Rôle: découpage chronologique, baselines, quatre régressions, sauvegarde et métriques.
- Entrées: DataFrame avec ou sans lags.
- Sorties: JSON des métriques et PipelineModel sauvegardé.
- Modèle retenu: Random Forest.

## src/train_classification.py
- Rôle: quantiles d'entraînement, quatre classes, deux classificateurs et matrice de confusion.
- Entrées: variables météorologiques, temporelles et calendrier.
- Sorties: meilleur modèle, seuils, accuracy, F1 et per-class metrics.
- Point important: `traffic_volume` n'est jamais une feature.

## src/streaming_app.py
- Rôle: lecture CSV, rechargement des modèles, prédictions, fenêtres et checkpoints.
- Entrées: dossiers `stream_input` et modèles sauvegardés.
- Sorties: JSON de prédictions et agrégats console.
- Point important: modèle sans lags pour assurer la disponibilité des features.
