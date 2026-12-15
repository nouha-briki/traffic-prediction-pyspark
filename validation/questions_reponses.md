# 40 questions de validation

## Spark et Big Data
1. **Qu'est-ce qu'Apache Spark ?** Un moteur distribué de traitement en mémoire pour le batch, SQL, ML et streaming.
2. **Rôle du Driver ?** Construire le plan logique, créer les jobs et coordonner les exécuteurs.
3. **Rôle des Executors ?** Exécuter les tâches et gérer les données en mémoire ou sur disque.
4. **Différence entre Job, Stage et Task ?** Un Job contient des actions; les stages sont des groupes séparés par les shuffles; les tasks sont les unités de calcul par partition.
5. **Qu'est-ce qu'une partition ?** Une subdivision du DataFrame distribuable sur les exécutors.
6. **Pourquoi préférer les DataFrames ?** Optimisation Catalyst, schéma explicite et API plus sûre que les RDD.
7. **Transformation vs action ?** Une transformation construit un plan paresseux; une action déclenche son exécution.
8. **Qu'est-ce qu'un shuffle ?** Redistribution des données entre partitions, souvent coûteuse.
9. **Comment réduire les shuffles ?** Filtrer tôt, éviter les actions répétées, cacher seulement les étapes utiles.
10. **Pourquoi cache() ?** Conserve en mémoire les DataFrames réutilisés plusieurs fois.

## Spark SQL et DataFrames
11. **À quoi sert le schéma explicite ?** Garantir les types et éviter l'inférence incorrecte.
12. **DataFrame vs Spark SQL ?** Même moteur; DataFrame API ou SQL peuvent être combinés.
13. **Pourquoi `dropna(subset=...)` ?** Supprimer les observations sans les variables indispensables.
14. **Pourquoi Window ?** Définir les variables temporelles à partir des lignes ordonnées avant la ligne courante.
15. **Pourquoi `percentile_approx` ?** Obtenir rapidement un seuil chronologique pour la séparation train/test.

## Feature engineering
16. **Pourquoi convertir Kelvin en Celsius ?** Le dataset fournit des Kelvin; Celsius rend les seuils interprétables.
17. **Qu'est-ce que `is_rush_hour` ?** Heures approximatives 7-9 et 16-18.
18. **Pourquoi l'encodage cyclique ?** Dire à Spark que 23 h est proche de 0 h et décembre proche de janvier.
19. **Pourquoi les lags ?** Représenter l'historique passé du volume.
20. **Pourquoi pas de fuite de données ?** Les lags utilisent uniquement des lignes antérieures via Window.

## Machine Learning
21. **Outil ML utilisé ?** Spark MLlib avec `pyspark.ml`.
22. **Modèles de régression testés ?** LinearRegression, DecisionTree, RandomForest et GBT.
23. **Métriques ?** RMSE, MAE et R².
24. **Pourquoi RMSE ici ?** Mesurer l'écart quadratique moyen entre volume réel et prédit.
25. **Pourquoi un modèle sans lags ?** Garantir des prédictions disponibles dès l'arrivée d'une observation streaming.
26. **Quel est le meilleur modèle batch ?** Random Forest avec lags.
27. **Résultat du batch avec lags ?** RMSE 282.51, MAE 179.27, R² 0.9794.
28. **Résultat sans lags ?** RMSE 527.86, MAE 295.39, R² 0.9280.
29. **Apport des lags ?** Ils améliorent nettement le RMSE sur cette série.
30. **Pourquoi les données ne sont pas mélangées ?** La validation aléatoire trahirait l'ordre temporel et provoquerait une fuite.

## Classification
31. **Combien de classes ?** Quatre: faible, modéré, élevé, congestionné.
32. **Comment sont définis les seuils ?** Quantiles 25 %, 50 % et 75 % appris sur le train uniquement.
33. **Seuils retenus ?** 1150, 3303 et 4906 véhicules.
34. **Pourquoi exclure `traffic_volume` des features ?** Il sert seulement à construire le label.
35. **Modèles testés ?** Régression logistique multiclasse et Random Forest.
36. **Résultat test ?** Accuracy 85.76 % et F1 85.81 %.
37. **Classe la plus fiable ?** Faible, avec F1 94.55 %.

## Structured Streaming
38. **Différence entre event time et processing time ?** Event time vient de l'observation; processing time vient du traitement du lot.
39. **À quoi sert avecWatermark ?** Retarder et borner l'attente des événements tardifs.
40. **Résultat du streaming ?** 41 fichiers simulés ont été traités avec le modèle sans lags et les sorties JSON ont été produites.

## Architecture Medallion et Spark UI
41. **Qu'est-ce que l'architecture Medallion ?** Une organisation des données en trois couches : Bronze (brut), Silver (nettoyé), Gold (prêt pour l'analyse et le ML).
42. **Comment est-elle appliquée ici ?** `write_layer` dans `src/run_pipeline.py` écrit chaque couche en Parquet dans `data/processed/bronze`, `silver` et `gold`, puis l'étape suivante la relit depuis le disque.
43. **Pourquoi Parquet ?** Format colonnaire compressé, qui conserve le schéma et que Spark lit plus vite qu'un CSV.
44. **Que contient la couche Gold ?** `traffic_features` (calendrier) et `traffic_features_lags` (calendrier + retards 1 h, 24 h, 168 h), qui alimentent directement les modèles.
45. **Comment voir l'exécution Spark ?** Dans la Spark UI, sur `http://localhost:4040`, pendant qu'une session tourne : jobs, stages, plans SQL et données en cache.
