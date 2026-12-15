# Démonstration technique

Durée recommandée: 10 à 15 minutes.

1. Présenter `README.md`, `src/` et les dossiers de sorties.
2. Ouvrir `reports/results/data_quality.json`.
3. Montrer les six figures EDA.
4. Ouvrir les deux résultats de régression et le résultat de classification.
5. Expliquer le meilleur modèle avec lags et le modèle sans lags utilisé en streaming.
6. Exécuter le streaming:

```powershell
$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-11.0.33.10001-hotspot"
$env:HADOOP_HOME = "$PWD\tools\hadoop"
$env:PYSPARK_PYTHON = "$PWD\.venv311\Scripts\python.exe"
$env:PYSPARK_DRIVER_PYTHON = $env:PYSPARK_PYTHON
& .\.venv311\Scripts\python.exe -m src.streaming_app --once
```

7. Montrer `reports/results/stream_predictions/` et les statistiques de fenêtres.
