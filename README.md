# Prédiction du trafic urbain avec PySpark

Projet universitaire de prédiction du volume de trafic I-94 et détection de congestion avec PySpark, Spark MLlib et Structured Streaming.

## Installation

```powershell
py -3.11 -m venv .venv311
.\\.venv311\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Java 11 est recommandé. Le projet utilise Java 11 et les binaires Hadoop Windows inclus sous `tools/hadoop`.

## Exécution

```powershell
.\scripts\run_all.ps1
```

Ou manuellement:

```powershell
$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-11.0.33.10001-hotspot"
$env:Path = "$env:JAVA_HOME\bin;$env:Path"
$env:HADOOP_HOME = "$PWD\tools\hadoop"
$env:Path = "$env:HADOOP_HOME\bin;$env:Path"
python -m src.run_pipeline
python -m src.streaming_app --once
```

## Résultats principaux

- Régression avec lags: Random Forest, RMSE 282.51, MAE 179.27, R² 0.9794.
- Régression sans lags: Random Forest, RMSE 527.40, MAE 297.20, R² 0.9281.
- Classification: Random Forest, accuracy 85.86 %, F1 85.89 %.
- Seuils de congestion: 1150 / 3303 / 4906 véhicules selon les quantiles appris sur le train.

Les résultats détaillés sont dans `reports/results/`, les figures dans `reports/figures/`, les modèles dans `models/` et les fichiers de streaming dans `data/stream_input/`.

## Interface

```powershell
.\.venv311\Scripts\streamlit run app.py
```

Onglets : prédiction interactive (modèles Spark sauvegardés), résultats des modèles, prédictions streaming, figures d'exploration.
