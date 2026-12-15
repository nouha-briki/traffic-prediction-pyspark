# Démonstration technique

Durée recommandée: 10 à 15 minutes.

1. Présenter `README.md`, `src/` et les dossiers de sorties.
2. Montrer l'architecture Medallion : `data/processed/bronze`, `silver` et `gold` (Parquet), puis `write_layer` dans `src/run_pipeline.py`. Pendant l'exécution, ouvrir la Spark UI (http://localhost:4040).
3. Ouvrir `reports/results/data_quality.json`.
4. Montrer les six figures EDA.
5. Ouvrir les deux résultats de régression et le résultat de classification.
6. Expliquer le meilleur modèle avec lags et le modèle sans lags utilisé en streaming.
7. Exécuter le streaming:

```powershell
$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-11.0.33.10001-hotspot"
$env:HADOOP_HOME = "$PWD\tools\hadoop"
$env:PYSPARK_PYTHON = "$PWD\.venv311\Scripts\python.exe"
$env:PYSPARK_DRIVER_PYTHON = $env:PYSPARK_PYTHON
& .\.venv311\Scripts\python.exe -m src.streaming_app --once
```

8. Montrer `reports/results/stream_predictions/` et les statistiques de fenêtres.
