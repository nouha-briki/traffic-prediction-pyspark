# Présentation du projet

## Problématique
Comment prévoir le volume de trafic I-94 et catégoriser la congestion à partir de données historiques, tout en traitant les observations nouvelles en continu ?

## Dataset
- Metro Interstate Traffic Volume, UCI ID 492.
- 48 177 observations après les contrôles.
- Période: octobre 2012 à septembre 2018.
- Cible: `traffic_volume`.

## Architecture
Architecture Medallion : Bronze (CSV brut en Parquet) -> Silver (nettoyage) -> Gold (feature engineering) -> découpage chronologique -> Spark ML -> sauvegarde des modèles -> simulation CSV -> Structured Streaming -> sorties JSON.

## Résultats
- Régression avec lags: Random Forest, RMSE 282.51, MAE 179.27, R² 0.9794.
- Régression sans lags: Random Forest, RMSE 527.86, MAE 295.39, R² 0.9280.
- Classification: Random Forest, accuracy 85.76 %, F1 85.81 %.
- Streaming validé sur 41 fichiers.
