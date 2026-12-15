# Commandes exactes

## Installation
```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Pipeline
```powershell
$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-11.0.33.10001-hotspot"
$env:HADOOP_HOME = "$PWD\tools\hadoop"
$env:PYSPARK_PYTHON = "$PWD\.venv311\Scripts\python.exe"
$env:PYSPARK_DRIVER_PYTHON = $env:PYSPARK_PYTHON
& .\.venv311\Scripts\python.exe -m src.run_pipeline
```

Couches Medallion produites dans `data/processed/bronze`, `silver` et `gold`. Spark UI pendant l'exécution : http://localhost:4040

## Streaming
```powershell
& .\.venv311\Scripts\python.exe -m src.streaming_app --once
```

## Tests
```powershell
& .\.venv311\Scripts\python.exe -m pytest -q
```
