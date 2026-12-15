# Rapport académique

## 1. Introduction
La gestion du trafic urbain nécessite d'exploiter les observations historiques pour anticiper les volumes et identifier les congestions.

## 2. Dataset
Le dataset officiel UCI Metro Interstate Traffic Volume contient 48 177 observations valides après contrôle, entre octobre 2012 et septembre 2018.

## 3. Architecture
Les données passent par un schéma explicite, un nettoyage, des variables calendaires/cycliques, des lags strictement historiques, des pipelines Spark ML, une séparation chronologique, la sauvegarde des modèles et Structured Streaming.

## 4. EDA
Les figures sauvegardées présentent la distribution du volume, les moyennes horaires, par jour et par mois, la météo et les corrélations numériques.

## 5. Régression
Le modèle avec lags atteint RMSE 282.51, MAE 179.27 et R² 0.9794 avec Random Forest. Sans lags, Random Forest atteint RMSE 527.40, MAE 297.20 et R² 0.9281. Les lags améliorent fortement la précision.

## 6. Classification
Random Forest atteint accuracy 85.86 % et F1 85.89 % sur le test. Les seuils sont 1150, 3303 et 4906 véhicules.

## 7. Streaming
Les observations test sont découpées en 41 fichiers CSV. Spark lit le dossier avec un schéma explicite, recharge les modèles et écrit les prédictions JSON avec checkpoints.

## 8. Limites
Une seule autoroute, données horaires historiques, absence d'accidents/travaux, météo limitée et streaming simulé.

## 9. Perspectives
Kafka, LSTM, Prophet/SARIMAX, MLflow, données temps réel et intégration de travaux routiers.
